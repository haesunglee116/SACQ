"""Load a GR00T N1.7 inference bundle for repeated action prediction."""
from contextlib import contextmanager, ExitStack
import copy
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch


def read_request(raw, *, suite=None):
    """Decode a saved GR00T observation batch from MessagePack bytes."""
    import msgpack
    import numpy as np

    def unpack(obj):
        if obj.get(b'nd') is True:
            dtype = np.dtype(obj[b'type'])
            if dtype.kind not in 'buif':
                raise ValueError('Unsupported observation dtype')
            return np.frombuffer(obj[b'data'], dtype=dtype).reshape(tuple(obj[b'shape'])).copy()
        if '__ndarray_class__' in obj:
            return np.load(io.BytesIO(obj['as_npy']), allow_pickle=False)
        return obj

    request = msgpack.unpackb(raw, object_hook=unpack)
    if not isinstance(request, dict) or not isinstance(request.get('request_id'), str):
        raise ValueError('Expected a GR00T request with a string request_id')
    obs = request.get('observation')
    key = 'annotation.human.action.task_description'
    if not isinstance(obs, dict) or not isinstance(obs.get(key), list):
        raise ValueError(f'Expected observation[{key!r}] to contain the batch of instructions')
    batch = len(obs[key])
    if not batch or not all(isinstance(s, str) and s.strip() for s in obs[key]):
        raise ValueError('Provide a nonempty instruction for each observation')
    google = suite == 'simpler_google' if suite is not None else 'state.rw' in obs
    cameras = ('image',) if google else ('image', 'wrist_image')
    frame_width = 320 if google else 256
    for name in cameras:
        image = obs.get('video.' + name)
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != (batch, 1, 256, frame_width, 3):
            raise ValueError(f'video.{name} requires a uint8 array shaped (B, 1, 256, {frame_width}, 3)')
    rotations = ('rx', 'ry', 'rz', 'rw') if google else ('roll', 'pitch', 'yaw')
    for name in ('x', 'y', 'z', *rotations, 'gripper'):
        state = obs.get('state.' + name)
        width = 2 if name == 'gripper' and not google else 1
        if (not isinstance(state, np.ndarray) or state.dtype != np.float32
                or state.shape != (batch, 1, width) or not np.isfinite(state).all()):
            raise ValueError(f'state.{name} requires finite float32 values shaped (B, 1, {width})')
    if request.get('options') is not None and not isinstance(request['options'], dict):
        raise ValueError('options must be null or a mapping')
    request.setdefault('options', None)
    return request


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def resolve(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Bundle path escapes root: ' + name)
    return path


def preflight(bundle, workspace):
    bundle, workspace = Path(bundle).resolve(), Path(workspace).resolve()
    cfg = json.loads((bundle / 'inference.json').read_text())
    if cfg.get('schema') != 'sacq_single_request_v1':
        raise ValueError('Unsupported inference bundle')
    if cfg.get('condition') not in ('bf16', 'sacq', 'sacq1.5'):
        raise ValueError('Expected a GR00T BF16 or SACQ policy bundle')
    for key in ('seed', 'denoising_steps'):
        if type(cfg.get(key)) is not int or cfg[key] < (1 if key == 'denoising_steps' else 0) or (key == 'seed' and cfg[key] >= 2**32):
            raise ValueError('Explicit valid ' + key + ' required')
    files = cfg['files']
    if not isinstance(files, dict) or not files:
        raise ValueError('Nonempty file inventory required')
    for name, digest in files.items():
        if sha(resolve(bundle, name)) != digest:
            raise ValueError('Input hash mismatch: ' + name)
    for key in ('model', 'processor'):
        directory = resolve(bundle, cfg[key])
        actual = {str(p.relative_to(bundle)) for p in directory.rglob('*') if p.is_file()}
        listed = {name for name in files if resolve(bundle, name).is_relative_to(directory)}
        if not actual or actual != listed:
            raise ValueError('Incomplete ' + key + ' inventory')
    if cfg['request'] not in files:
        raise ValueError('Request missing from inventory')
    plan = dict(condition=cfg['condition'], selected_suites=[cfg['suite']])
    if cfg['condition'] != 'bf16':
        model = copy.deepcopy(cfg['workshop_model'])
        keys = ('vlm', 'dit') if cfg['suite'] == 'simpler_google' else ('vlm', 'dit', 'vlm_spec', 'dit_spec')
        refs = [model[k] for k in keys] + model['gptq']
        for ref in refs:
            if files.get(ref['path']) != ref['sha256']:
                raise ValueError('Unbound quantized artifact: ' + ref['path'])
            ref['path'] = str(resolve(bundle, ref['path']))
        plan['workshop_model'] = model
    elif 'workshop_model' in cfg:
        raise ValueError('BF16 bundle must not contain a quantized model')
    receipt = json.loads((workspace / 'SOURCE_RECEIPT.json').read_text())
    if not receipt.get('sources'):
        raise ValueError('Empty source receipt')
    for row in receipt['sources']:
        if sha(resolve(workspace, row['file'])) != row['sha256']:
            raise ValueError('Staged source drift: ' + row['file'])
    if not (workspace / 'libero_pro_eval/Isaac-GR00T-N1.7/gr00t/policy/gr00t_policy.py').is_file():
        raise ValueError('Prepare a complete pinned GR00T checkout first')
    return cfg, plan


@contextmanager
def _seeded(seed):
    """Use a bundle seed without changing the caller's random streams."""
    if seed is None:
        yield
        return
    import numpy as np
    import torch

    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[0]):
            random.seed(seed)
            np.random.seed(seed)
            torch.default_generator.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class _Policy:
    def __init__(self, policy, installation, paths):
        self._policy = policy
        self.installation = installation
        self._paths = paths

    def get_action(self, observation, options=None, *, seed=None):
        """Predict a GR00T action batch. Supply a seed to replay one call."""
        import numpy as np
        import torch
        with patch.object(sys, 'path', self._paths + sys.path), torch.cuda.device(0), torch.inference_mode(), _seeded(seed):
            actions, _ = self._policy.get_action(observation, options)
        arrays = {key: np.asarray(value) for key, value in actions.items()}
        if not arrays or any(value.size == 0 or not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError('Empty or nonfinite actions')
        return arrays


def load_policy(bundle, *, workspace, activations="a16"):
    """Load a policy using a16 or a8 activation precision."""
    bundle, workspace = Path(bundle).resolve(), Path(workspace).resolve()
    cfg, plan = preflight(bundle, workspace)
    return _load_verified(bundle, workspace, cfg, plan, activations=activations)


def _compiler_print(message, **kwargs):
    # The pinned GR00T compiler prints one progress line for each installed layer.
    if message.startswith(('[quant-compiler] forcing ', '[quant-compiler] optimizing ',
                           '[quant-compiler] applied codebook overlay to ')):
        logging.getLogger(__name__).debug('%s', message)
    else:
        print(message, **kwargs)


def _load_verified(bundle, workspace, cfg, plan, *, activations="a16"):
    google = cfg['suite'] == 'simpler_google'
    if google and activations != 'a16':
        raise ValueError('SimplER Google bundles use A16')
    if activations not in ('a8', 'a16') or (activations == 'a8' and cfg['condition'] == 'bf16'):
        raise ValueError('Use a16 for BF16 or a16/a8 for a SACQ policy')
    if sys.flags.optimize:
        raise ValueError('Use Python with assertions enabled for GR00T installation')
    forbidden = ('VLM_', 'DIT_', 'ACT_QUANT', 'ACTION_HEAD_', 'TAC_', 'GR00T_CODEBOOK_', 'GR00T_CAPTURE_')
    if any(k.startswith(forbidden) for k in os.environ):
        raise ValueError('Remove inherited quantization/capture environment controls')
    paths = [str(workspace / p) for p in (
        'libero_pro_eval/Isaac-GR00T-N1.7', 'libero_pro_eval', 'gr00t_final_seed17_20260922',
        'libero_transfer_quantstats_20260922', 'simplerenv_n17_feasibility_2026_08_27')]
    groot = sys.modules.get('gr00t')
    if groot is not None and str(Path(paths[0])/'gr00t') not in list(groot.__path__):
        raise ValueError('Use the same prepared GR00T workspace for all policies in a process')
    import torch
    import transformers
    from huggingface_hub import constants as hub_constants
    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, 'path', paths + sys.path))
        stack.enter_context(patch.dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'))
        stack.enter_context(patch.object(hub_constants, 'HF_HUB_OFFLINE', True))
        if not torch.cuda.is_available():
            raise RuntimeError('A CUDA GPU is required by the model installer')
        stack.enter_context(torch.cuda.device(0))
        stack.enter_context(_seeded(cfg['seed']))
        for cls in (transformers.AutoProcessor, transformers.Qwen3VLProcessor,
                    transformers.Qwen3VLForConditionalGeneration):
            original = cls.from_pretrained
            def local(cls, name, *args, _original=original, **kwargs):
                if str(name) == 'nvidia/Cosmos-Reason2-2B':
                    name = str(resolve(bundle, cfg['processor']))
                    kwargs['local_files_only'] = True
                return _original(name, *args, **kwargs)
            stack.enter_context(patch.object(cls, 'from_pretrained', classmethod(local)))

        from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper
        from gr00t.data.embodiment_tags import EmbodimentTag
        from model_install import install
        embodiment = EmbodimentTag.SIMPLER_ENV_GOOGLE if google else EmbodimentTag.LIBERO_PANDA
        core = Gr00tPolicy(embodiment, str(resolve(bundle, cfg['model'])),
                           device='cuda:0', strict=True)
        core.model.eval().requires_grad_(False)
        if {p.dtype for p in core.model.parameters()} != {torch.bfloat16}:
            raise ValueError('Expected a BF16 checkpoint before installation')
        if core.model.action_head.num_inference_timesteps != cfg['denoising_steps']:
            raise ValueError('Checkpoint denoising setting differs from the bundle')
        if cfg['condition'] != 'bf16':
            from gr00t.eval import cosmos_quant_shim
            stack.enter_context(patch.object(cosmos_quant_shim, 'print', _compiler_print, create=True))
        with torch.inference_mode():
            if google and cfg['condition'] != 'bf16':
                from .gr00t_simpler import install_weights
                installation = install_weights(core.model, plan['workshop_model'])
            else:
                installation = install(core.model, plan, cfg['suite'])
            if activations == 'a8':
                from .gr00t_a8 import install as install_a8
                installation['a8'] = install_a8(core.model, plan['workshop_model'])
            return _Policy(Gr00tSimPolicyWrapper(core), installation, paths)
