"""Evaluate allocation candidates against decoded reference actions."""
import torch

from policy_inputs import move_to_device
from decode_actions import decode_action_torch_libero


@torch.no_grad()
def decoded_action_only(
    policy,
    backbone_inputs,
    action_inputs,
    seed: int | list[int] | tuple[int, ...],
    cached_vlm=None,
):
    """Exact proxy forward returning only the tensor consumed by the search."""
    action_head = policy.model.action_head
    if cached_vlm is None:
        backbone_output = policy.model.backbone(backbone_inputs)
        features = action_head._encode_features(backbone_output, action_inputs)
        vl_embeds = features.backbone_features
        state_features = features.state_features
        image_mask = backbone_output.image_mask
        backbone_attention_mask = backbone_output.backbone_attention_mask
    else:
        vl_embeds, image_mask, backbone_attention_mask = cached_vlm
        embodiment_id = action_inputs.embodiment_id
        state = action_inputs.state
        assert state.shape[1] == action_head.config.state_history_length
        state = state.view(state.shape[0], 1, -1)
        state_features = action_head.state_encoder(state, embodiment_id)

    embodiment_id = action_inputs.embodiment_id
    batch_size = vl_embeds.shape[0]
    device = vl_embeds.device
    seeds = [seed] if isinstance(seed, int) else list(seed)
    if len(seeds) not in (1, batch_size):
        raise ValueError(
            f"expected one seed or one seed per batch item, got "
            f"{len(seeds)} seeds for batch size {batch_size}"
        )
    if len(seeds) == 1:
        seeds *= batch_size
    # Generate every item's initial diffusion noise independently.  This is
    # exactly the same RNG contract as evaluating batch-size-one requests in
    # sequence and lets the allocator batch deterministic proxy forwards.
    noises = []
    for item_seed in seeds:
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(item_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(item_seed)
            noises.append(
                torch.randn(
                    size=(
                        1,
                        action_head.config.action_horizon,
                        action_head.action_dim,
                    ),
                    dtype=vl_embeds.dtype,
                    device=device,
                )
            )
    actions = torch.cat(noises, dim=0)

    dt = 1.0 / action_head.num_inference_timesteps
    vel_strength = torch.ones_like(actions)
    for step_idx in range(action_head.num_inference_timesteps):
        t_cont = step_idx / float(action_head.num_inference_timesteps)
        t_discretized = int(t_cont * action_head.num_timestep_buckets)
        timesteps_tensor = torch.full(
            size=(batch_size,), fill_value=t_discretized, device=device
        )
        action_features = action_head.action_encoder(
            actions, timesteps_tensor, embodiment_id
        )
        if action_head.config.add_pos_embed:
            pos_ids = torch.arange(
                action_features.shape[1], dtype=torch.long, device=device
            )
            pos_embs = action_head.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs
        sa_embs = torch.cat((state_features, action_features), dim=1)

        if action_head.config.use_alternate_vl_dit:
            model_output = action_head.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                timestep=timesteps_tensor,
                image_mask=image_mask,
                backbone_attention_mask=backbone_attention_mask,
            )
        else:
            model_output = action_head.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                timestep=timesteps_tensor,
            )
        pred = action_head.action_decoder(model_output, embodiment_id)
        pred_velocity = pred[:, -action_head.action_horizon :]
        actions = actions + dt * pred_velocity * vel_strength

    return decode_action_torch_libero(policy, actions).detach().cpu().float()


def prepare_fast_round(replica, subset_idx):
    """Move requests once and cache the VLM side invariant to DiT trials."""
    prepared = {}
    action_head = replica.policy.model.action_head
    with torch.no_grad():
        for index in subset_idx:
            request_id, batch, action_input = replica.batches[index]
            batch_device = move_to_device(
                batch, replica.device, torch.bfloat16
            )
            action_device = move_to_device(
                action_input, replica.device, torch.bfloat16
            )
            backbone_output = replica.policy.model.backbone(batch_device)
            features = action_head._encode_features(backbone_output, action_device)
            cached_vlm = (
                features.backbone_features,
                backbone_output.image_mask,
                backbone_output.backbone_attention_mask,
            )
            prepared[index] = (
                request_id,
                batch_device,
                action_device,
                cached_vlm,
            )
    return prepared


def measure_fast_exact(replica, subset_idx, prepared, use_cached_vlm: bool):
    """Average relative action error over the selected requests."""
    errors = []
    for index in subset_idx:
        request_id, batch, action_input, cached_vlm = prepared[index]
        action = decoded_action_only(
            replica.policy,
            batch,
            action_input,
            seed=7000 + index,
            cached_vlm=cached_vlm if use_cached_vlm else None,
        ).to(torch.float64)
        reference = replica.refs[request_id]
        errors.append(
            ((action - reference).norm() / reference.norm().clamp_min(1e-9)).item()
        )
    return sum(errors) / len(errors)
