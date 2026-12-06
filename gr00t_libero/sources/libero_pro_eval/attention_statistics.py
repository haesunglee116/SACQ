from __future__ import annotations
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
import tree
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.server_client import MsgSerializer
from projection_codebooks import LayerCache, layer_module_name, project_qk
from policy_inputs import collate_request, move_to_device


def load_batches(policy: Gr00tPolicy, request_dir: Path, limit: int) -> list[tuple[str, Any, Any]]:
    batches = []
    for path in sorted(request_dir.glob("*.msgpack"))[:limit]:
        payload = MsgSerializer.from_bytes(path.read_bytes())
        collated = collate_request(policy, payload["observation"])
        backbone_inputs, action_inputs = policy.model.prepare_input(collated)
        batches.append(
            (
                payload["request_id"],
                tree.map_structure(lambda v: v.cpu() if isinstance(v, torch.Tensor) else v, backbone_inputs),
                tree.map_structure(lambda v: v.cpu() if isinstance(v, torch.Tensor) else v, action_inputs),
            )
        )
    return batches


def decoder_layer_name(layer_idx: int) -> str:
    return f"backbone.model.model.language_model.layers.{layer_idx}"


def collect_qk_calibration(
    policy: Gr00tPolicy,
    batches: list[tuple[str, Any, Any]],
    layer_indices: list[int],
    device: torch.device,
    max_cache_tokens_per_layer: int,
) -> dict[int, LayerCache]:
    named_modules = dict(policy.model.named_modules())
    caches = {idx: LayerCache(layer_idx=idx, name=layer_module_name(idx)) for idx in layer_indices}
    handles = []
    for idx in layer_indices:
        attn = named_modules[layer_module_name(idx)]

        def make_hook(layer_idx: int):
            def hook(module: nn.Module, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                x = kwargs["hidden_states"]
                cos, sin = kwargs["position_embeddings"]
                attention_mask = kwargs.get("attention_mask")
                q, _k, krep = project_qk(module, x, cos, sin, module.q_proj.weight.detach(), module.k_proj.weight.detach())
                caches[layer_idx].add(
                    x=x,
                    q=q,
                    krep=krep,
                    cos=cos,
                    sin=sin,
                    attention_mask=attention_mask,
                    max_cache_tokens=max_cache_tokens_per_layer,
                )

            return hook

        handles.append(attn.register_forward_pre_hook(make_hook(idx), with_kwargs=True))

    for req_idx, (_req_id, backbone_cpu, _action_cpu) in enumerate(batches, start=1):
        print(f"[qk-action] calibration forward {req_idx}/{len(batches)}", flush=True)
        backbone_inputs = move_to_device(backbone_cpu, device, torch.bfloat16)
        _ = policy.model.backbone(backbone_inputs)

    for handle in handles:
        handle.remove()
    return caches


def input_metric_from_cache(cache: LayerCache, device: torch.device) -> torch.Tensor:
    xtx = None
    n_tokens = 0
    for x_cpu in cache.x_chunks:
        x = x_cpu.to(device=device, dtype=torch.float32).reshape(-1, x_cpu.shape[-1])
        part = x.t().matmul(x)
        xtx = part if xtx is None else xtx + part
        n_tokens += int(x.shape[0])
    if xtx is None:
        if cache.input_sq is None:
            raise ValueError(f"Layer {cache.layer_idx} has no cached input statistics")
        return torch.diag(cache.input_sq.to(device=device, dtype=torch.float32).clamp_min(1e-12))
    xtx = xtx / max(n_tokens, 1)
    xtx = 0.5 * (xtx + xtx.t())
    return xtx
