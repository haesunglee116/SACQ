"""Generate an action chunk from a saved observation batch.

Run in the GR00T policy environment. Only load trusted model artifacts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


# Support direct invocation from a source checkout before installing the wheel.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sacq.gr00t import _load_verified, preflight, read_request, resolve, sha


def custom_request(path, *, suite=None):
    raw = Path(path).read_bytes()
    return read_request(raw, suite=suite), hashlib.sha256(raw).hexdigest()


def run(bundle, workspace, output, request_path=None, *, activations="a16"):
    if sys.flags.optimize:
        raise ValueError('Python -O is unsupported: original installers use assertions')
    cfg, plan = preflight(bundle, workspace)
    request, request_hash = custom_request(request_path, suite=cfg['suite']) if request_path is not None else (None, cfg['files'][cfg['request']])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    try:
        import numpy as np
        import torch

        print('Loading model', flush=True)
        policy = _load_verified(Path(bundle).resolve(), Path(workspace).resolve(), cfg, plan, activations=activations)
        if request is None:
            raw = resolve(Path(bundle), cfg['request']).read_bytes()
            if cfg['suite'] == 'simpler_google':
                request = read_request(raw, suite=cfg['suite'])
            else:
                from gr00t.policy.server_client import MsgSerializer
                request = MsgSerializer.from_bytes(raw)
        print('Generating actions', flush=True)
        arrays = policy.get_action(request['observation'], request['options'], seed=cfg['seed'])
        np.savez(output / 'actions.npz', **arrays)
        result = dict(status='COMPLETE', scope='single_request_inference',
                      condition=cfg['condition'], activations=activations, request_id=request['request_id'], request_sha256=request_hash,
                      config_sha256=sha(bundle / 'inference.json'), entrypoint_sha256=sha(__file__),
                      source_receipt_sha256=sha(workspace / 'SOURCE_RECEIPT.json'),
                      seed=cfg['seed'], denoising_steps=cfg['denoising_steps'],
                      actions={k: list(v.shape) for k, v in arrays.items()},
                      actions_sha256=sha(output / 'actions.npz'), install=policy.installation,
                      gpu=torch.cuda.get_device_name(), torch_version=torch.__version__)
        (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k: result[k] for k in ('status', 'condition', 'actions')}))
    except BaseException as error:
        (output / 'failure.json').write_text(json.dumps(dict(status='FAILED', error=str(error))))
        raise


def main(*, activation_choices=('a16', 'a8')):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--bundle', required=True, type=Path)
    p.add_argument('--workspace', required=True, type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--check', action='store_true', help='Hash/input checks only; no GPU imports')
    p.add_argument('--activations', choices=activation_choices, default='a16')
    p.add_argument('--request', type=Path, help='Use a local GR00T observation batch instead of the bundled request')
    a = p.parse_args()
    if a.check:
        cfg, _ = preflight(a.bundle, a.workspace)
        if a.request is not None:
            custom_request(a.request, suite=cfg['suite'])
        print(json.dumps(dict(status='INPUTS_VERIFIED', condition=cfg['condition'], gpu_tested=False)))
    else:
        if a.output is None:
            p.error('--output is required for inference')
        run(a.bundle, a.workspace, a.output, a.request, activations=a.activations)


if __name__ == '__main__':
    main()
