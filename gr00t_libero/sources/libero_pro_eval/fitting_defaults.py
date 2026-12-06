from __future__ import annotations
import os
import sys
from pathlib import Path
PROJ = Path("@WORKSPACE@/libero_pro_eval")
REPO = PROJ / "Isaac-GR00T-N1.7"
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(REPO))
QA = PROJ / "quantization_analysis"
VLM_ENV = {
    # full deployed stack for the LLM; DiT deliberately untouched by the shim
    "VLM_BITS": "2", "DIT_BITS": "16",
    "VLM_QUANT_MODE": "uniform", "DIT_QUANT_MODE": "uniform", "VLM_ROTATION_MODE": "none",
    "VLM_FORCE_BITS_SPECS_FILE": os.environ.get("VLM_FORCE_BITS_SPECS_FILE_OVERRIDE")
    or str(QA / "gr00t_full7_6bit_rollout_2026-07-12/env/bits_2p1_vlm_force_bits_specs.txt"),
    "VLM_2BIT_CODEBOOK_PACKED": "1", "VLM_2BIT_CODEBOOK_MODE": "act_vector_kmeans",
    "VLM_2BIT_CODEBOOK_SAMPLE": "200000", "VLM_2BIT_CODEBOOK_ITERS": "12",
    "VLM_2BIT_CODEBOOK_VECTOR_DIM": "4", "VLM_2BIT_CODEBOOK_SIZE": "256",
    "VLM_2BIT_CODEBOOK_SEED": "20260601",
    "VLM_CODEBOOK_OVERLAY_PATH": str(QA / "gr00t_full7_2p1_packed_2026-07-13/full7_2p1_packed_refined.pt"),
    "ACTION_HEAD_SINGLE_EMBODIMENT_ID": "2",
    "DIT_INCLUDE_ADALN": "0",
}
