from __future__ import annotations
import torch
from hqq.core.quantize import BaseQuantizeConfig, HQQLinear


def replace_module(root: torch.nn.Module, full_name: str, new_module: torch.nn.Module) -> None:
    parent = root
    parts = full_name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def quantize_visual_linears(model: torch.nn.Module, *, nbits: int, group_size: int, device: str) -> int:
    candidates: list[tuple[str, torch.nn.Linear]] = []
    for name, module in model.named_modules():
        if name.startswith("backbone.model.model.visual.") and isinstance(module, torch.nn.Linear):
            candidates.append((name, module))
    for name, module in candidates:
        cfg = BaseQuantizeConfig(nbits=nbits, group_size=group_size, axis=1)
        hqq = HQQLinear(module, quant_config=cfg, compute_dtype=torch.bfloat16, device=device, del_orig=True)
        replace_module(model, name, hqq)
    return len(candidates)
