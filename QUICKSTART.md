# SACQ quickstart

## Generate actions with GR00T N1.7 on GPU

Run the commands from the SACQ source checkout to generate an action chunk from a saved LIBERO Spatial observation batch using GR00T N1.7.

Use Linux x86_64 with Python 3.10 or newer, an NVIDIA GPU, driver, CUDA development toolkit, C++ compiler, Git, curl and uv. The released W1.5A16 example was validated on RTX 4090 with CUDA toolkit 12.4. Allow about 30 GB for model inputs, cache and intermediates, plus space for the policy environment. The model download requires Hugging Face access to [NVIDIA Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B).

**One-time setup.** Pick a new working directory outside the checkout. The installer creates the pinned Python 3.10.19 policy environment. The source preparer exports the required GR00T revision from the full clone and applies the release overlays.

```bash
work="$PWD/../sacq-spatial"
mkdir -p "$work"
uv build --wheel --out-dir "$work/wheel"
python3 gr00t_libero/environments/install_policy.py \
    --env "$work/policy" --artifacts "$work/build-artifacts" \
    --sacq-wheel "$work"/wheel/sacq_research-*.whl
git clone https://github.com/NVIDIA/Isaac-GR00T.git "$work/Isaac-GR00T"
python3 gr00t_libero/pipeline.py prepare \
    --gr00t-checkout "$work/Isaac-GR00T" --workspace "$work/workspace"
```

**Generate actions.** Activate the policy environment and sign in once with the account that has model access. The example downloads the pinned Spatial inputs, verifies their hashes and runs one inference call.

```bash
source "$work/policy/bin/activate"
python -c 'from huggingface_hub import login; login()'
bash examples/spatial_action.sh "$work" "$work/action-1"
```

A successful run prints `COMPLETE`. Open `$work/action-1/actions.npz` for the named action arrays and `$work/action-1/result.json` for their shapes and input identities. To repeat, reuse the same working directory and choose a fresh output such as `"$work/action-2"`.

## Try the quantization code on CPU

From the repository root, create a Python environment and install SACQ. This example uses a generated weight matrix and input activations.

```bash
uv venv --python 3.11 ../sacq-cpu
source ../sacq-cpu/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e .
python -m examples.cpu_pipeline
```

The output shows the layer shape and the reconstruction error before and after calibration. Open [the example](examples/cpu_pipeline.py) to see how to call the codebook fitter, index reassignment, and calibration layer on tensors.

## Prepare codebook fitting for GR00T

The 2-bit LIBERO preset takes four suite checkpoints, the Cosmos processor, and calibration requests. Prepare the GR00T workspace as above. In `fitting-inputs.json`, enter absolute paths on your machine:

```json
{
  "workspace": "/path/to/prepared/workspace",
  "processor": "/path/to/cosmos-processor",
  "models": {
    "libero_spatial": "/path/to/models/spatial",
    "libero_object": "/path/to/models/object",
    "libero_goal": "/path/to/models/goal",
    "libero_10": "/path/to/models/long"
  },
  "vlm_requests": "/path/to/language-fitting-requests",
  "dit_requests": "/path/to/action-fitting-requests",
  "output_root": "/path/to/quantization-outputs"
}
```

Each request directory must contain exactly 64 selected `.msgpack` files. To prepare the fitting commands, use a new output directory:

```bash
python3 gr00t_libero/preset_stages.py fitting \
  --bindings fitting-inputs.json --output-dir fitting-plan
```

The command writes `fitting-plan/stage-row.json` with the commands, input hashes, and expected outputs. To execute a configured pipeline stage, use its execution configuration with the driver:

```bash
python3 gr00t_libero/pipeline.py check --config /path/to/execution.json --stage fitting
python3 gr00t_libero/pipeline.py run --config /path/to/execution.json --stage fitting
```

The execution configuration supplies the workspace, policy Python executable, protocol manifest, and stage definitions. Use the generated stage row as its `stages.fitting` entry. [Pipeline driver](gr00t_libero/pipeline.py) · [2-bit preset](gr00t_libero/presets/gr00t_libero_sacq2_seed17.json)
