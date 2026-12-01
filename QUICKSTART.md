# Generate actions with SACQ W1.5A16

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
