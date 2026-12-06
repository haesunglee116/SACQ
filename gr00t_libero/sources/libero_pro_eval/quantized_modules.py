from __future__ import annotations
import os
import sys
from contextlib import contextmanager
from pathlib import Path
import torch
PROJ = Path("@WORKSPACE@/libero_pro_eval")
REPO = PROJ / "Isaac-GR00T-N1.7"
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(REPO))
from gr00t.eval.cosmos_quant_shim import PackedAffineEmbedding


@contextmanager
def patched_env(values: dict[str, str]):
    old = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def replace_module(root: torch.nn.Module, full_name: str, new_module: torch.nn.Module) -> torch.nn.Module:
    parent = root
    parts = full_name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    old = getattr(parent, parts[-1])
    setattr(parent, parts[-1], new_module)
    return old


def replace_embedding(model: torch.nn.Module, nbits: int, group_size: int, drop_lm_head: bool) -> None:
    parent = model.get_submodule("backbone.model.model.language_model")
    emb = parent.embed_tokens
    if not isinstance(emb, torch.nn.Embedding):
        raise TypeError(f"embed_tokens is not nn.Embedding: {type(emb)}")
    parent.embed_tokens = PackedAffineEmbedding.from_embedding(emb, nbits=nbits, group_size=group_size)
    if drop_lm_head and hasattr(model.backbone.model, "lm_head"):
        model.backbone.model.lm_head = torch.nn.Identity()
    del emb
