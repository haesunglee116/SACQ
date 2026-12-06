"""Tensor identity and prepared-input inference for the A8 runtime."""
import hashlib

import torch


def bitsha(x):
    raw = x.detach().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest()


def prepared(policy, backbone_inputs, action_inputs):
    features = policy.model.backbone(backbone_inputs)
    return policy.model.action_head.get_action(features, action_inputs).action_pred
