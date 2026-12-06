# SACQ quickstart

## Setup

From the source checkout, use Linux x86_64 with an NVIDIA GPU, driver, CUDA toolkit, C++ compiler, Python 3.10+, Git, curl and uv. The Spatial example used an RTX 4090 and CUDA toolkit 12.4. Allow about 30 GB for its inputs and cache, plus space for the policy environment. Sign in with access to [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B).

```bash
work="$PWD/../sacq-work"
bash tools/setup_gr00t.sh "$work"
source "$work/policy/bin/activate"
python -c 'from huggingface_hub import login; login()'
```

<a id="generate-actions-with-gr00t-n17-on-gpu"></a>

<a id="run-the-spatial-policy"></a>

## Run a LIBERO policy

Choose `spatial`, `object`, `goal`, or `long`. Each W1.5 download includes one saved observation batch. Use the same bundle for either activation precision.

```bash
suite=spatial
bundle="$work/inputs/$suite"
python -m gr00t_libero.download_inference --suite "$suite" --output "$bundle"
python -m gr00t_libero.inference --bundle "$bundle" --workspace "$work/workspace" --output "$work/action-1"
```

The default is A16. For A8 on an RTX 4090, install SageAttention once in the policy environment using a CUDA 12.8 toolkit, then pass `--activations a8`. Both modes write decoded actions to `actions.npz` in the output directory.

```bash
CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4 uv pip install --no-build-isolation --no-deps \
  'git+https://github.com/thu-ml/SageAttention.git@d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5'
python -m gr00t_libero.inference --bundle "$bundle" --workspace "$work/workspace" --activations a8 --output "$work/action-2"
```

### Use your own observation

Provide two 256 × 256 RGB images, the measured LIBERO end-effector pose and both gripper joint positions from the same observation. Replace the example values below.

```bash
python -m gr00t_libero.request_io \
    --image front.png --wrist-image wrist.png \
    --pose 0.42 0.10 0.23 0.0 1.57 0.0 --gripper 0.02 -0.02 \
    --instruction "Pick up the bowl" --output "$work/my-observation.msgpack"
python -m gr00t_libero.inference --bundle "$bundle" --workspace "$work/workspace" \
    --request "$work/my-observation.msgpack" --output "$work/my-action"
```

In Python, load the policy once and call `get_action` with each LIBERO observation dictionary. This example reads the bundled observation.

```python
from pathlib import Path
from sacq.gr00t import load_policy, read_request

work = Path("../sacq-work")
bundle = work / "inputs/spatial"
policy = load_policy(bundle, workspace=work / "workspace", activations="a16")
obs = read_request((bundle / "request.msgpack").read_bytes())["observation"]
actions = policy.get_action(obs)
```

## Run a SimplER Google policy

Use the same GR00T environment. Choose `--bits 1.5` or `--bits 2`. Both models use BF16 activations and take a Google Robot observation.

```bash
bundle="$work/inputs/simpler-google-w2"
python -m gr00t_simpler.download_inference --bits 2 --output "$bundle"
python -m gr00t_simpler.inference --bundle "$bundle" --workspace "$work/workspace" --output "$work/google-action"
```

For your own Google Robot observation, provide a 320 × 256 RGB frame, the measured end-effector position and quaternion (x, y, z, w), gripper closedness, and instruction.

```bash
python -m gr00t_simpler.request_io --image camera.png \
    --position 0.42 0.10 0.23 --quaternion 0 0 0 1 --gripper 0.0 \
    --instruction "Pick up the can" --output "$work/google.msgpack"
python -m gr00t_simpler.inference --bundle "$bundle" --workspace "$work/workspace" \
    --request "$work/google.msgpack" --output "$work/my-google-action"
```

### Quantize a Google Robot checkpoint

Download the calibration observations once. Choose `--bits 1.5` or `--bits 2` to reuse the corresponding allocation, or add `--allocation search` to find a new allocation for your checkpoint.

```bash
python -m gr00t_simpler.download_calibration --output "$work/google-calibration"
python -m gr00t_simpler.quantize --workspace "$work/workspace" --data-root "$work/google-calibration" \
    --model /path/to/google-robot-bf16 --bits 2 --output "$work/google-quantized"
python -m gr00t_simpler.inference --workspace "$work/workspace" \
    --bundle "$work/google-quantized/bundle" --output "$work/google-quantized-action"
```

The manifest includes 64 fitting/allocation requests, 512 training requests and 128 validation requests. Quantization uses the visible GPUs on one host. Pass `--gpus 1` for one GPU or `--prepare-only` with a separate output directory to verify inputs on CPU.

## Quantize your GR00T checkpoint

Use a GR00T N1.7 BF16 checkpoint for LIBERO Panda. Download the four calibration suites once, then reuse the public 2-bit allocation to fit and calibrate your checkpoint. The indices below are example positions in each training split. The Cosmos processor downloads on demand, or supply a local copy with `--processor PATH`.

```bash
python -m gr00t_libero.download_calibration --output "$work/calibration"
python -m gr00t_libero.quantize \
    --workspace "$work/workspace" --data-root "$work/calibration" \
    --suite libero_spatial --model /path/to/your/checkpoint \
    --fit-train-indices 0-15 --output "$work/quantized"
```

Open `$work/quantized/bundle` with the same Python API, or run its included observation on the command line.

```bash
python -m gr00t_libero.inference --workspace "$work/workspace" \
    --bundle "$work/quantized/bundle" --output "$work/quantized-action"
```

By default, quantization uses the visible GPUs on one host. Use `--gpus 1` for a single GPU or `CUDA_VISIBLE_DEVICES` to select devices. Each worker needs room for the policy. Calibration uses up to six devices for a global batch of six. Use `--prepare-only` with a separate output directory to check inputs on CPU.

### Search for a new allocation

Place the four checkpoints under `$models/{libero_spatial,libero_object,libero_goal,libero_10}`. The search shares Spatial language codebooks and exports the selected suite. Choose 16 training requests per suite for fitting and 10 more for search. Indices start at zero.

```bash
python -m gr00t_libero.quantize \
    --workspace "$work/workspace" --data-root "$work/calibration" \
    --suite libero_spatial --allocation search --models-root "$models" \
    --fit-train-indices 0-15 --search-train-indices 16-25 --output "$work/searched"
```

## Try the quantization code on CPU

Run the [single-layer example](examples/cpu_pipeline.py) in a separate environment to fit a codebook, reassign indices and calibrate scales.

```bash
uv venv --python 3.11 ../sacq-cpu
source ../sacq-cpu/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e .
python -m examples.cpu_pipeline
```
