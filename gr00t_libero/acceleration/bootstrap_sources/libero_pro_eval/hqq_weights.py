from __future__ import annotations
import torch


def quantize_weight_hqq(weight: torch.Tensor, nbits: int, group_size: int, device: torch.device) -> torch.Tensor:
    from hqq.core.quantize import BaseQuantizeConfig, HQQLinear

    out_features, in_features = weight.shape
    eff_group = group_size
    if in_features % group_size != 0:
        for candidate in [64, 32, 16, 8, 4, 2, 1]:
            if candidate <= group_size and in_features % candidate == 0:
                eff_group = candidate
                break

    temp = torch.nn.Linear(
        in_features,
        out_features,
        bias=False,
        device=device,
        dtype=torch.bfloat16,
    )
    temp.weight.data.copy_(weight.to(torch.bfloat16))
    cfg = BaseQuantizeConfig(nbits=nbits, group_size=eff_group, axis=1)
    hqq = HQQLinear(
        temp,
        quant_config=cfg,
        compute_dtype=torch.bfloat16,
        device=device,
        del_orig=True,
    )
    return hqq.dequantize().to(torch.float32)
