from __future__ import annotations
from typing import Any
import torch
import tree
from gr00t.policy.gr00t_policy import Gr00tPolicy, _rec_to_dtype
from decode_actions import decode_action_torch_libero


def normalize_flat_observation(policy: Gr00tPolicy, observation: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(observation)
    expected_language_keys = tuple(policy.modality_configs["language"].modality_keys)
    if not any(key in normalized for key in expected_language_keys):
        for fallback in (
            "annotation.human.action.task_description",
            "annotation.human.coarse_action",
            "task",
        ):
            if fallback in normalized:
                normalized[expected_language_keys[0]] = normalized[fallback]
                break
    return normalized


def collate_request(policy: Gr00tPolicy, observation: dict[str, Any]) -> dict[str, Any]:
    normalized = normalize_flat_observation(policy, observation)
    collated_inputs = policy.processor.process_observation(normalized, policy.embodiment_tag)
    return _rec_to_dtype(collated_inputs, dtype=torch.bfloat16)


def move_to_device(x: Any, device: torch.device, dtype: torch.dtype) -> Any:
    def _to(v):
        if isinstance(v, torch.Tensor):
            if torch.is_floating_point(v):
                return v.to(device=device, dtype=dtype)
            return v.to(device=device)
        return v

    return tree.map_structure(_to, x)


@torch.no_grad()
def run_outputs(policy: Gr00tPolicy, backbone_inputs: Any, action_inputs: Any, seed: int) -> dict[str, torch.Tensor]:
    action_head = policy.model.action_head
    backbone_output = policy.model.backbone(backbone_inputs)
    features = action_head._encode_features(backbone_output, action_inputs)
    vl_embeds = features.backbone_features
    state_features = features.state_features
    embodiment_id = action_inputs.embodiment_id
    batch_size = vl_embeds.shape[0]
    device = vl_embeds.device

    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        actions = torch.randn(
            size=(batch_size, action_head.config.action_horizon, action_head.action_dim),
            dtype=vl_embeds.dtype,
            device=device,
        )

    dt = 1.0 / action_head.num_inference_timesteps
    vel_strength = torch.ones_like(actions)
    final_dit_output = None

    for step_idx in range(action_head.num_inference_timesteps):
        t_cont = step_idx / float(action_head.num_inference_timesteps)
        t_discretized = int(t_cont * action_head.num_timestep_buckets)
        timesteps_tensor = torch.full(size=(batch_size,), fill_value=t_discretized, device=device)
        action_features = action_head.action_encoder(actions, timesteps_tensor, embodiment_id)
        if action_head.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = action_head.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs
        sa_embs = torch.cat((state_features, action_features), dim=1)

        if action_head.config.use_alternate_vl_dit:
            model_output = action_head.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                timestep=timesteps_tensor,
                image_mask=backbone_output.image_mask,
                backbone_attention_mask=backbone_output.backbone_attention_mask,
            )
        else:
            model_output = action_head.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                timestep=timesteps_tensor,
            )
        final_dit_output = model_output
        pred = action_head.action_decoder(model_output, embodiment_id)
        pred_velocity = pred[:, -action_head.action_horizon :]
        actions = actions + dt * pred_velocity * vel_strength

    assert final_dit_output is not None
    decoded = decode_action_torch_libero(policy, actions)
    return {
        "dit_input": vl_embeds.detach().cpu().float(),
        "final_dit_output": final_dit_output.detach().cpu().float(),
        "final_action_pred": actions.detach().cpu().float(),
        "final_decoded_action": decoded.detach().cpu().float(),
    }
