from __future__ import annotations
import json
from pathlib import Path
PROJ = Path("@WORKSPACE@/libero_pro_eval")


def local_ckpt(suite: str = "libero_spatial") -> str:
    lustre = PROJ / f"models-gr00t-n17-libero/{suite}"
    local = Path(f"@WORKSPACE@/scratch/models-gr00t-n17-libero/{suite}")
    try:
        shared_index = lustre / "model.safetensors.index.json"
        local_index = local / "model.safetensors.index.json"
        # Existence alone is not a sufficient cache key: a stale node-local
        # checkpoint can have the same filenames and silently change every
        # calibration result.  The small index must match byte-for-byte, and
        # every referenced shard must match the immutable source size+mtime.
        if local_index.read_bytes() != shared_index.read_bytes():
            raise RuntimeError("node-local checkpoint index differs from shared source")
        idx = json.loads(shared_index.read_text())["weight_map"]
        files = set(idx.values())
        fresh = all(
            (local / f).exists()
            and (local / f).stat().st_size == (lustre / f).stat().st_size
            and (local / f).stat().st_mtime_ns == (lustre / f).stat().st_mtime_ns
            for f in files
        )
        if fresh:
            return str(local)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return str(lustre)
    return str(lustre)
