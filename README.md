# SACQ: Structure-Aware Codebook Quantization for Ultra-Low-Bit Vision-Language-Action Models

Haesung Lee and Insu Han · KAIST

[Paper](https://arxiv.org/abs/2610.41408) · [Project page and results](https://haesunglee116.github.io/SACQ_page/) · [Quickstart](QUICKSTART.md) · [Downloads](https://github.com/haesunglee116/SACQ/releases)

SACQ compresses vision-language-action policies by fitting codebooks to the role of each projection and allocating bits according to their effect on the predicted action. This repository provides the GR00T N1.7 implementation, LIBERO and SimplER Google calibration data, and inference examples for quantized policies.

## Quickstart

[Set up the GR00T environment](QUICKSTART.md#setup) once, then choose a workflow.

| I want to… | Start here |
|---|---|
| Generate actions from an observation | [LIBERO](QUICKSTART.md#run-a-libero-policy) · [SimplER Google](QUICKSTART.md#run-a-simpler-google-policy) |
| Apply SACQ to my GR00T N1.7 checkpoint | [LIBERO](QUICKSTART.md#quantize-your-gr00t-checkpoint) · [SimplER Google](QUICKSTART.md#quantize-a-google-robot-checkpoint) |

## Available artifacts

| Artifact | What you can do with it | Download or source |
|---|---|---|
| GR00T N1.7 · W1.5 weights | Run Spatial, Object, Goal, or Long with A16 or A8 activations. | [Four LIBERO policies](https://github.com/haesunglee116/SACQ/releases/tag/weights-w1p5-v1) |
| SimplER Google · W1.5 and W2 | Generate Google Robot actions or download calibration observations. | [Quickstart](QUICKSTART.md#run-a-simpler-google-policy) · [Weights and observations](https://github.com/haesunglee116/SACQ/releases/tag/simpler-google-v1) |
| LIBERO calibration observations | Load 576 training and 64 validation requests per suite for Spatial, Object, Goal, and Long. | [Four suite archives](https://github.com/haesunglee116/SACQ/releases/tag/calibration-v1) · [File manifest](data/libero_calibration/manifest.json) |
| GR00T–LIBERO quantization pipeline | Run fitting, mixed-bit allocation, index reassignment, and action calibration with the required model and calibration inputs. | [Pipeline code](gr00t_libero/) · [SACQ2 preset](gr00t_libero/presets/gr00t_libero_sacq2_seed17.json) |

## Citation

```bibtex
@misc{lee2026sacq,
  title         = {SACQ: Structure-Aware Codebook Quantization for
                   Ultra-Low-Bit Vision-Language-Action Models},
  author        = {Lee, Haesung and Han, Insu},
  year          = {2026},
  eprint        = {2610.41408},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.41408}
}
```

## License

Original SACQ code is licensed under Apache-2.0. Third-party components and model artifacts retain their respective licenses. [License](LICENSE) · [Third-party notices](third_party/NOTICES.md)
