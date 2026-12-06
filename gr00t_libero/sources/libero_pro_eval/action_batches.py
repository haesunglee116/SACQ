from __future__ import annotations
from pathlib import Path
from typing import Any
import torch
import tree
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.server_client import MsgSerializer
from policy_inputs import collate_request


def load_batches(policy: Gr00tPolicy, request_dir: Path, limit: int) -> list[tuple[str, Any, Any]]:
    """Keep action_inputs. The VLM original discards them because
    `policy.model.backbone(...)` is all it needs; the DiT lives in the action
    head and never runs without them.
    """
    batches = []
    for path in sorted(request_dir.glob("*.msgpack"))[:limit]:
        payload = MsgSerializer.from_bytes(path.read_bytes())
        collated = collate_request(policy, payload["observation"])
        backbone_inputs, action_inputs = policy.model.prepare_input(collated)
        to_cpu = lambda s: tree.map_structure(lambda v: v.cpu() if isinstance(v, torch.Tensor) else v, s)
        batches.append((payload["request_id"], to_cpu(backbone_inputs), to_cpu(action_inputs)))
    return batches
