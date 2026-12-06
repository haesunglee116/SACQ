from __future__ import annotations
from gr00t.policy.gr00t_policy import Gr00tPolicy


def build_policy(model_path: str, device: str) -> Gr00tPolicy:
    policy = Gr00tPolicy("LIBERO_PANDA", model_path, device=device)
    policy.model.eval()
    for param in policy.model.parameters():
        param.requires_grad_(False)
    return policy
