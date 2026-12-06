"""INT8 projection and INT8-QK/FP8-PV attention for GR00T N1.7 LIBERO."""
import copy
from types import MethodType

import torch
import torch.nn.functional as F


def _row_scale(matrix):
    maximum = matrix.float().abs().amax(dim=1, keepdim=True)
    return torch.where(maximum > 0, maximum / 127.0, 1.0)


def _encode(matrix, scale):
    return (matrix.float() / scale).clamp(-127, 127).round().to(torch.int8)


def _weight(layer):
    if isinstance(layer, torch.nn.Linear):
        return layer.weight
    return layer.dequantize_weight()


def _linear(layer, x):
    rows = x.reshape(-1, x.shape[-1])
    sa = _row_scale(rows)
    aq = _encode(rows, sa)
    # CUDA int_mm requires more than 16 rows and a complete GEMM tile.
    padded_rows = max(32, (len(rows) + 15) // 16 * 16)
    if padded_rows != len(rows):
        aq = F.pad(aq, (0, 0, 0, padded_rows - len(rows)))
    wq = _encode(_weight(layer), layer.sacq_weight_scale)
    acc = torch._int_mm(aq, wq.t())[:len(rows)]
    value = acc.float() * layer.sacq_weight_scale.t()
    if layer.bias is None:
        value = value * sa
    else:
        value = torch.addcmul(layer.bias.float(), value, sa)
    return value.to(torch.bfloat16).reshape(*x.shape[:-1], wq.shape[0])


def _sage(q, k, v, scale):
    from sageattention import sageattn_qk_int8_pv_fp8_cuda

    # The upstream SM89 FP32 accumulation kernel runs on the default stream.
    current = torch.cuda.current_stream(q.device)
    default = torch.cuda.default_stream(q.device)
    default.wait_stream(current)
    with torch.cuda.stream(default):
        for tensor in (q, k, v):
            tensor.record_stream(default)
        result = sageattn_qk_int8_pv_fp8_cuda(
            q.contiguous(), k.contiguous(), v.contiguous(), tensor_layout='HND',
            is_causal=False, sm_scale=scale, qk_quant_gran='per_thread',
            pv_accum_dtype='fp32+fp32', smooth_k=True, smooth_v=False, return_lse=False)
    current.wait_stream(default)
    result.record_stream(current)
    return result


def _vision_attention(module, q, k, v, attention_mask, *, scaling, dropout=0.0,
                      is_causal=False, **kwargs):
    if attention_mask is not None or is_causal or dropout:
        raise ValueError('Expected unmasked GR00T vision self-attention')
    return _sage(q, k, v, scaling).transpose(1, 2), None


class _ActionAttention:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None):
        if encoder_hidden_states is not None or attention_mask is not None or hidden_states.ndim != 3:
            raise ValueError('Expected unmasked GR00T action self-attention')
        batch, length, _ = hidden_states.shape
        def heads(projection):
            return projection(hidden_states).reshape(batch, length, attn.heads, -1).transpose(1, 2)
        q, k, v = heads(attn.to_q), heads(attn.to_k), heads(attn.to_v)
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        result = _sage(q, k, v, attn.scale).transpose(1, 2).reshape(batch, length, -1)
        return attn.to_out[1](attn.to_out[0](result))


def install(model, manifest):
    from gr00t.eval.cosmos_quant_shim import PrecomputedPackedVectorCodebookLinear
    from transformers import AttentionInterface

    if torch.cuda.get_device_capability() != (8, 9):
        raise ValueError('GR00T A8 uses the SM89 SageAttention kernel (RTX 4090)')
    try:
        from sageattention import sageattn_qk_int8_pv_fp8_cuda
    except ImportError as exc:
        raise ImportError('Install the A8 SageAttention dependency in the GR00T policy environment') from exc
    packed = {name for name, layer in model.named_modules() if isinstance(layer, PrecomputedPackedVectorCodebookLinear)}
    scalar = {ref['layer'] for ref in manifest['gptq']}
    names = (packed | scalar) - {'action_head.model.proj_out_2'}
    if len(names) != 441 or packed & scalar:
        raise ValueError('Expected the GR00T LIBERO scope of 441 A8 projections')
    for name in sorted(names):
        layer = model.get_submodule(name)
        weight = _weight(layer)
        if weight.ndim != 2 or weight.dtype != torch.bfloat16 or layer.training:
            raise ValueError(f'Expected a frozen BF16 reconstruction for {name}')
        layer.register_buffer('sacq_weight_scale', _row_scale(weight), persistent=False)
        layer.forward = MethodType(_linear, layer)

    visual = model.backbone.model.model.visual.blocks
    blocks = model.action_head.model.transformer_blocks
    if len(visual) != 24 or len(blocks) != 32:
        raise ValueError('Expected the GR00T N1.7 vision and action transformers')
    AttentionInterface.register('sacq_libero_a8', _vision_attention)
    for block in visual:
        attn = block.attn
        attn.config = copy.copy(attn.config)
        attn.config._attn_implementation = 'sacq_libero_a8'
    for block in blocks[1::2]:
        attn = block.attn1
        if (attn.is_cross_attention or attn.group_norm is not None or attn.spatial_norm is not None
                or attn.residual_connection or attn.rescale_output_factor != 1):
            raise ValueError('Unexpected GR00T action self-attention configuration')
        attn.set_processor(_ActionAttention())
    return dict(projections=len(names), vision_attention=len(visual), action_self_attention=len(blocks)//2)
