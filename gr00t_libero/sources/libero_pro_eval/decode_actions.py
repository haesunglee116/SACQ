from __future__ import annotations
import torch
from gr00t.policy.gr00t_policy import Gr00tPolicy


def decode_action_torch_libero(
    policy: Gr00tPolicy,
    action_pred: torch.Tensor,
) -> torch.Tensor:
    """Torch version of decode_action for LIBERO.

    LIBERO uses absolute non-EEF actions with min/max unnormalization only, so we can
    reproduce decode_action exactly enough for training without the numpy processor path.
    """
    embodiment_tag = policy.embodiment_tag.value
    action_cfg = policy.processor.modality_configs[embodiment_tag]["action"]
    norm_params = policy.processor.state_action_processor.norm_params[embodiment_tag]["action"]
    mean_std_keys = set(action_cfg.mean_std_embedding_keys or [])
    action_horizon = len(action_cfg.delta_indices)

    decoded_groups = []
    start_idx = 0
    for key in action_cfg.modality_keys:
        params = norm_params[key]
        joint_dim = int(params["dim"].item())
        group = action_pred[..., :action_horizon, start_idx : start_idx + joint_dim].to(torch.float32)
        start_idx += joint_dim

        if key in mean_std_keys:
            mean = torch.as_tensor(params["mean"], device=group.device, dtype=group.dtype)
            std = torch.as_tensor(params["std"], device=group.device, dtype=group.dtype)
            decoded = group * std + mean
        else:
            min_vals = torch.as_tensor(params["min"], device=group.device, dtype=group.dtype)
            max_vals = torch.as_tensor(params["max"], device=group.device, dtype=group.dtype)
            decoded = (torch.clamp(group, -1.0, 1.0) + 1.0) / 2.0 * (max_vals - min_vals) + min_vals

        decoded_groups.append(decoded)

    return torch.cat(decoded_groups, dim=-1)
