"""Prepare fixed-input A8 inference with explicit action noise."""
import inspect
import json
import re
import sys
import types
from pathlib import Path

rows = padded = 0
first_observation = first_noise = None
noise_proxy = None


def nested(flat, policy):
    result = {name: {} for name in ['video', 'state', 'language']}
    for modality in result:
        for key in policy.modality_configs[modality].modality_keys:
            name = ('annotation.human.coarse_action' if key == 'task' and 'annotation.human.coarse_action' in flat else key) if modality == 'language' else modality + '.' + key
            value = flat[name]
            result[modality][key] = [[str(item)] for item in value] if modality == 'language' else value
    return result


def set_rows(c, actual):
    global rows, padded
    assert rows == padded == 0 and actual > 0
    rows, padded = actual, (actual + 15) // 16 * 16
    # Reported native configs are shape-specific. Only row dimensions change;
    # their algorithm attributes, FP32 scales and accumulator flags do not.
    cfg = c['native_fp8_heuristic_selector']
    def dimensions(value):
        if isinstance(value, list):
            return [dimensions(x) for x in value]
        if type(value) is int:
            return rows if value == 156 else padded if value == 160 else value
        return value
    for geometry in cfg['target_geometries']:
        for key in ['A_shape', 'B_shape']:
            geometry[key] = dimensions(geometry[key])
    original = cfg['frozen_selected_config_by_descriptor']
    cfg['frozen_selected_config_by_descriptor'] = {
        re.sub(r'(?<!\d)(156|160)(?!\d)', lambda m: str(rows if m[0] == '156' else padded), key): value
        for key, value in original.items()}
    c['rollout_actual_layout'] = dict(language_rows=rows, original_physical_padding=padded,
                                     numeric_recipe_changed=False, original_rows=156)


class CanonicalNoise:
    def __init__(self, head, value):
        import torch
        assert 'GR00T_NOISE_SEED' not in __import__('os').environ
        self.buffer = value.to(device='cuda:0').clone()
        assert self.buffer.dtype == torch.bfloat16
        original = head.get_action_with_features
        raw = inspect.unwrap(original.__func__)
        self.torch = raw.__globals__['torch']
        self.original = original
        namespace = dict(raw.__globals__, torch=self)
        patched = types.FunctionType(raw.__code__, namespace, raw.__name__, raw.__defaults__, raw.__closure__)
        patched.__kwdefaults__ = raw.__kwdefaults__
        head.get_action_with_features = types.MethodType(torch.no_grad()(patched), head)
        self.draws = 0

    def __getattr__(self, name):
        return getattr(self.torch, name)

    def randn(self, *args, **kwargs):
        shape = kwargs.get('size', args[0] if len(args) == 1 else args)
        assert tuple(shape) == tuple(self.buffer.shape)
        assert kwargs['dtype'] == self.buffer.dtype and 'generator' not in kwargs
        self.draws += 1
        return self.buffer.clone()

    def select(self, value):
        assert value.shape == self.buffer.shape and value.dtype == self.buffer.dtype
        self.buffer.copy_(value)


def install_noise(policy):
    global noise_proxy
    assert noise_proxy is None and first_noise is not None
    noise_proxy = CanonicalNoise(policy.model.action_head, first_noise)


def complete(policy,c,observation,receipt,bi,ai,expected_rng):
    from omni_a8_all_rng_snapshot_r1 import snapshot
    assert receipt['denoising_steps']==4 and receipt['a8_scope']['actual_8bit_projection_count']==441
    assert receipt['whole_model_graph_validation']['all25_action_bytes_exact'] and snapshot()==expected_rng
    receipt['status']='PERROW_BOOTSTRAP_ALL441_NATIVE_PAYLOAD_OWN25_AND_GRAPH_PASS'
    receipt['actual_rollout_layout']=c['rollout_actual_layout']
    receipt['noise']=dict(source='Canonical currentepisode/firstquery repeatedonlyforstartupchecks',global_random_draw_replaced_by_explicit_noise=True,noise_shape=list(noise_proxy.buffer.shape))
    target=Path(c['output_directory'])/'BOOTSTRAP_NATIVE_PASS.json';target.write_text(json.dumps(receipt,indent=2))
    return dict(policy=policy,contract=c,bootstrap=receipt,bootstrap_path=str(target))


def build(contract_path, observation, noise):
    global first_observation, first_noise
    first_observation, first_noise = observation, noise
    import importlib.util
    spec = importlib.util.spec_from_file_location('rollout_bootstrap_policy', Path(__file__).with_name('bootstrap_policy_perrow_int8_r5.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old_argv = sys.argv
    try:
        sys.argv = [module.__file__, '--protocol', str(contract_path), '--arm', json.loads(Path(contract_path).read_text())['isolation']['source_arm']]
        return module.main()
    finally:
        sys.argv = old_argv
