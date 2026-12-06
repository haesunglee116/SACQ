"""GR00T Google fitting, scalar quantization, and index reassignment workers."""
import argparse
from datetime import timedelta
import hashlib
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from gr00t_libero.gptq_core import GPTQAccumulator
from gr00t_libero.stage import module
from sacq.gr00t import read_request
from sacq.gr00t_simpler import install_layers
from sacq.index_correction import atomic_save, compensate_packed
from sacq.statistics import FullMoment
from .quantize import SCALAR_BITS, csv_rows, read, scalar_path, vector_path


class Runtime:
    def __init__(self, job):
        self.job = job
        self.root = Path(job['root'])
        self.base = Path(job['workspace']) / 'libero_pro_eval'
        self.source = self.base / 'quantization_analysis/workshop_fixedalloc_refit_20260919/source'
        self.data = Path(job['data'])
        self.splits = read(self.data / 'manifest.json')['splits']
        self.device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
        torch.cuda.set_device(self.device)

    def policy(self):
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        core = Gr00tPolicy(EmbodimentTag.SIMPLER_ENV_GOOGLE, self.job['model'],
                           device=str(self.device), strict=True)
        core.model.eval().requires_grad_(False)
        if (core.model.action_head.num_inference_timesteps != self.job['denoising_steps']
                or {p.dtype for p in core.model.parameters()} != {torch.bfloat16}):
            raise ValueError('Expected a four-step BF16 Google Robot policy')
        return core

    def batches(self, core, split):
        import tree
        from policy_inputs import collate_request

        rows = self.splits[split]
        if split == 'fitting_allocation':
            rows = sorted(rows, key=lambda row: row['file'])
        result = []
        for row in rows:
            raw = (self.data / row['file']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row['sha256']:
                raise ValueError(f"Changed calibration request: {row['file']}")
            request = read_request(raw, suite='simpler_google')
            if request['request_id'] != row['request_id']:
                raise ValueError(f"Unexpected request ID in {row['file']}")
            bb, ai = core.model.prepare_input(collate_request(core, request['observation']))
            cpu = lambda x: x.cpu() if isinstance(x, torch.Tensor) else x
            result.append((request['request_id'], tree.map_structure(cpu, bb), tree.map_structure(cpu, ai)))
        return result

    def action(self, core, batch, seed):
        from policy_inputs import move_to_device
        if not hasattr(self, '_runner'):
            path = self.base / 'quantization_analysis/workshop_metricv2_calibration_20260919/source'
            self._runner = module(path / 'train_centroid_ft_2026_08_05.py', 'sacq_google_trajectory').run_action_grad
        _, bb, ai = batch
        return self._runner(core, move_to_device(bb, self.device, torch.bfloat16),
                            move_to_device(ai, self.device, torch.bfloat16), seed)

    def install(self, core, rows, *, corrected=False):
        weights = {}
        bits = {name: 4 for name in self.job['vision']}
        for row in rows:
            name, k = row['layer'], int(row['k'])
            if k in SCALAR_BITS:
                bits[name] = SCALAR_BITS[k]
            else:
                path = self.root / 'indices' / (name + '.pt') if corrected else vector_path(self.root, row)
                weights[name] = torch.load(path, map_location='cpu', weights_only=True)['packed']
        frozen = {n: dict(bits=b, path=scalar_path(self.root, n, b)) for n, b in bits.items()}
        with torch.no_grad():
            install_layers(core.model, weights, frozen)
        return weights


def fitting(rt, stage, options):
    def load_batches(core, directory, limit):
        batches = rt.batches(core, 'fitting_allocation')
        if limit != len(batches):
            raise ValueError('Fitting request count differs from the calibration manifest')
        return batches

    filename = {'vlm': 'vlm_fitter', 'dit': 'dit_fitter', 'metrics': 'dit_metrics'}[stage]
    fitter = module(rt.source / (filename + '.py'), 'sacq_google_' + stage)
    requests = ['--request-dir', str(rt.data / 'requests'), '--limit', str(len(rt.splits['fitting_allocation']))]
    metrics = str(rt.root / 'metrics')
    if stage == 'metrics':
        fitter.load_batches = load_batches
        argv = ['--out-dir', metrics, '--ckpt', rt.job['model'], *requests, '--ff-up-activation-curvature', 'diag_mean']
    else:
        size, listing = options
        dest = str(rt.root / 'fits' / size)
        packed = ['--packed', '--packed-only']
        if stage == 'vlm':
            fitter.local_ckpt = lambda: rt.job['model']
            fitter.build_policy = lambda checkpoint, device: rt.policy()
            fitter.load_batches = load_batches
            argv = ['--out-dir', dest, *requests, '--max-tokens', str(sys.maxsize),
                    '--seed', '20260713', '--sample-size', '50000', '--iters', '8', '--codebook-size', size,
                    '--only-layers', listing, '--swiglu-down-curvature', 'diag', *packed]
        else:
            argv = ['--suite', 'google', '--k', size, '--modules-file', listing, '--metrics-dir', metrics,
                    '--fits-dir', dest, '--ff-up-activation-curvature', 'diag_mean', *packed]
    with patch.object(sys, 'argv', [filename, *argv]):
        if stage == 'dit':
            fitter.main(strict_metrics=True, checkpoint=rt.job['model'])
        elif stage == 'metrics':
            fitter.main(google=True)
        else:
            fitter.main()


@torch.no_grad()
def moments(rt, stage, targets):
    core = rt.policy()
    index = stage == 'index'
    names = targets if index else [name for name, bits in targets]
    originals = {n: core.model.get_submodule(n).weight.detach().cpu().clone() for n in names} if index else {}
    packed = rt.install(core, csv_rows(rt.root / 'allocation.csv')) if index else {}
    stats = {}
    hooks = []
    try:
        for n in names:
            layer = core.model.get_submodule(n)
            acc = FullMoment(layer.in_features, rt.device, 2048) if index else GPTQAccumulator(layer)
            stats[n] = acc
            add = acc.add if index else acc.add_batch
            hooks.append(layer.register_forward_pre_hook(lambda m, args, add=add: add(args[0])))
        batches = rt.batches(core, 'train')
        for i, batch in enumerate(batches):
            for acc in stats.values():
                if index:
                    acc.begin_request()
            rt.action(core, batch, 7000 + i)
            if index:
                for name, acc in stats.items():
                    if acc.request_calls != (rt.job['denoising_steps'] if name.startswith('action_head.') else 1):
                        raise ValueError(f'Incomplete index statistics for {name}')
    finally:
        for hook in hooks:
            hook.remove()
    if index:
        for name in names:
            acc = stats.pop(name)
            result, _ = compensate_packed(packed[name], originals.pop(name).to(rt.device),
                                          acc.total.div_(acc.rows), block_columns=128, damping=0.1)
            atomic_save({'packed': result}, rt.root / 'indices' / (name + '.pt'))
    else:
        for name, bits in targets:
            acc = stats.pop(name)
            if acc.nsamples == 0:
                raise ValueError(f'Missing scalar statistics for {name}')
            moment = acc.H
            for b in bits:
                acc.H = moment.clone() if b != bits[-1] else moment
                weight, _, _ = acc.fasterquant(bits=b, groupsize=64, blocksize=128, percdamp=.01, symmetric=False)
                atomic_save(dict(layer=name, bits=b, weight=weight.cpu()), scalar_path(rt.root, name, b))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('job', type=Path)
    p.add_argument('stage', choices=('metrics', 'vlm', 'dit', 'scalar', 'index', 'search', 'calibrate'))
    p.add_argument('options', nargs='*')
    args = p.parse_args()
    job = read(args.job)
    base = Path(job['workspace']) / 'libero_pro_eval'
    sys.path[:0] = [str(base / 'Isaac-GR00T-N1.7'), str(base)]
    import transformers
    with ExitStack() as stack:
        for cls in (transformers.AutoProcessor, transformers.Qwen3VLProcessor, transformers.Qwen3VLForConditionalGeneration):
            original = cls.from_pretrained

            def local(cls, name, *a, _load=original, **kw):
                return _load(job['processor'] if str(name) == 'nvidia/Cosmos-Reason2-2B' else name, *a, **kw)

            stack.enter_context(patch.object(cls, 'from_pretrained', classmethod(local)))
        rt = Runtime(job)
        if args.stage in ('metrics', 'vlm', 'dit'):
            fitting(rt, args.stage, args.options)
        elif args.stage in ('index', 'scalar'):
            torch.backends.cuda.matmul.allow_tf32 = True
            moments(rt, args.stage, read(args.options[0]))
        else:
            import torch.distributed as dist
            dist.init_process_group('nccl', timeout=timedelta(hours=4))
            try:
                if args.stage == 'search':
                    from .allocation import search
                    search(rt)
                else:
                    from .calibration import calibrate
                    calibrate(rt)
            finally:
                dist.destroy_process_group()


if __name__ == '__main__':
    main()
