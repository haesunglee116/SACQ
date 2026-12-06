"""Install SACQ weights on a GR00T N1.7 Google Robot policy."""
import os
from unittest.mock import patch


def install_weights(model, manifest):
    import torch
    weights = {}
    for scope in ('vlm', 'dit'):
        layers = torch.load(manifest[scope]['path'], map_location='cpu', weights_only=True)
        if weights.keys() & layers.keys():
            raise ValueError('Multiple codebooks for the same layer')
        weights.update(layers)
    frozen = {row['layer']: row for row in manifest['gptq']}
    if (len(weights) != manifest['expected_sacq_count'] or len(frozen) != manifest['expected_gptq_count']
            or len(frozen) != len(manifest['gptq']) or weights.keys() & frozen.keys()):
        raise ValueError('Incomplete or overlapping layer assignments')
    return install_layers(model, weights, frozen)


def install_layers(model, weights, frozen):
    import torch
    from gr00t.eval.cosmos_quant_shim import (
        PrecomputedPackedVectorCodebookLinear,
        quantize_gr00t_vlm27_dit4,
    )
    from quantized_modules import replace_embedding, replace_module

    device = next(model.parameters()).device
    settings = {
        'ACTION_HEAD_SINGLE_EMBODIMENT_ID': '0',
        'VLM_BITS': '16', 'DIT_BITS': '4',
        'VLM_QUANT_MODE': 'uniform', 'DIT_QUANT_MODE': 'uniform',
        'VLM_ROTATION_MODE': 'none', 'VLM_DROP_LM_HEAD': '1',
        'DIT_INCLUDE_ADALN': '0', 'DIT_SKIP_VL_SELF_ATTENTION': '0',
    }
    biases = {name: model.get_submodule(name).bias for name in (*weights, *frozen)}
    with patch.dict(os.environ, settings):
        quantize_gr00t_vlm27_dit4(model, group_size=64, device=str(device))
    replace_embedding(model, nbits=4, group_size=64, drop_lm_head=True)
    for name, packed in weights.items():
        if packed['format'] != 'packed_vector_codebook_v1':
            raise ValueError(f'Unexpected codebook format in {name}')
        layer = PrecomputedPackedVectorCodebookLinear(packed, biases[name], str(device))
        replace_module(model, name, layer)
    for name, ref in frozen.items():
        payload = torch.load(ref['path'], map_location='cpu', weights_only=True)
        weight = payload['weight']
        if payload['layer'] != name or payload['bits'] != ref['bits'] or weight.dtype != torch.bfloat16:
            raise ValueError(f'Invalid scalar weights for {name}')
        bias = biases[name]
        layer = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None,
                                device=device, dtype=weight.dtype)
        layer.weight.copy_(weight)
        if bias is not None:
            layer.bias.copy_(bias)
        replace_module(model, name, layer)
    model.eval().requires_grad_(False)
    return {'method': 'sacq', 'count': len(weights), 'gptq_frozen': len(frozen)}
