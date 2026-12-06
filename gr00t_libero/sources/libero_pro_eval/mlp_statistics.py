from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import torch
import torch.nn as nn
from attention_statistics import decoder_layer_name
from policy_inputs import move_to_device


def mlp_name(layer_idx: int) -> str:
    return f"{decoder_layer_name(layer_idx)}.mlp"


def proj_name(layer_idx: int, proj: str) -> str:
    return f"{mlp_name(layer_idx)}.{proj}"


@dataclass
class MlpInputCache:
    layer_idx: int
    max_tokens: int
    chunks: list[torch.Tensor] = field(default_factory=list)
    token_count: int = 0

    def add(self, h: torch.Tensor) -> None:
        flat = h.detach().reshape(-1, h.shape[-1])
        self.token_count += int(flat.shape[0])
        cached = sum(int(x.shape[0]) for x in self.chunks)
        keep = min(int(flat.shape[0]), max(0, self.max_tokens - cached))
        if keep:
            self.chunks.append(flat[:keep].to("cpu", dtype=torch.bfloat16))

    def tensor(self, device: torch.device) -> torch.Tensor:
        if not self.chunks:
            raise ValueError(f"No cached MLP inputs for layer {self.layer_idx}")
        return torch.cat(self.chunks, dim=0).to(device=device, dtype=torch.float32)


@torch.no_grad()
def collect_mlp_inputs(
    policy: Any,
    batches: list[tuple[str, Any, Any]],
    layer_indices: list[int],
    device: torch.device,
    max_tokens_per_layer: int,
) -> dict[int, MlpInputCache]:
    named_modules = dict(policy.model.named_modules())
    caches = {idx: MlpInputCache(idx, max_tokens_per_layer) for idx in layer_indices}
    handles = []
    for idx in layer_indices:
        mlp = named_modules[mlp_name(idx)]

        def make_hook(layer_idx: int):
            def hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
                caches[layer_idx].add(inputs[0])

            return hook

        handles.append(mlp.register_forward_pre_hook(make_hook(idx)))

    try:
        for req_idx, (_req_id, backbone_cpu, _action_cpu) in enumerate(batches, start=1):
            print(f"[swiglu] calibration forward {req_idx}/{len(batches)}", flush=True)
            backbone_inputs = move_to_device(backbone_cpu, device, torch.bfloat16)
            _ = policy.model.backbone(backbone_inputs)
    finally:
        for handle in handles:
            handle.remove()
    return caches


def silu_derivative(x: torch.Tensor) -> torch.Tensor:
    sigmoid = torch.sigmoid(x)
    return sigmoid * (1.0 + x * (1.0 - sigmoid))
