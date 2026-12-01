# Setup: vLLM on Windows via WSL2 (RTX 3050, 4 GB)

vLLM runs on Linux with an NVIDIA GPU. On Windows, run it inside WSL2 (Ubuntu). WSL2 uses the Windows NVIDIA driver, so you do not install a Linux driver.

## 1. Install WSL2 and Ubuntu (once, admin PowerShell)

```powershell
wsl --install -d Ubuntu-22.04
```

Reboot when asked, then open **Ubuntu** from the Start menu and create a Linux user.

## 2. Confirm the GPU is visible inside WSL

```bash
nvidia-smi
```

You should see the `NVIDIA GeForce RTX 3050` with about 4096 MiB. If not, update the Windows NVIDIA driver and run `wsl --update` in PowerShell.

## 3. Install build tools, uv, and Python 3.12

vLLM compiles small CUDA kernels with Triton at startup, so it needs a C compiler:

```bash
sudo apt update && sudo apt install -y build-essential
```

Then install uv and Python 3.12.

vLLM does not support Python 3.13 yet, so use 3.12. `uv` downloads it for you.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
```

## 4. Get the repo and create a virtual environment

The repo lives on the Windows drive, so it is visible from WSL under `/mnt/c`:

```bash
cd /mnt/c/Users/gvnik/hpc-llm-serving
uv venv --python 3.12 ~/venvs/vllm
source ~/venvs/vllm/bin/activate
uv pip install -r requirements-serve.txt
uv pip install -r requirements.txt
```

The first install downloads PyTorch and vLLM (several GB), so it takes a while.

## 5. Start the server

```bash
source ~/venvs/vllm/bin/activate
cd /mnt/c/Users/gvnik/hpc-llm-serving
bash serve/start_vllm.sh
```

The first run downloads the model (about 1 GB) from Hugging Face. Wait for `Application startup complete`.

## 6. Check it works

In a second Ubuntu window:

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen2.5-1.5B-Instruct-AWQ", "prompt": "Hello", "max_tokens": 16}'
```

Then run a smoke test of the load generator:

```bash
source ~/venvs/vllm/bin/activate
cd /mnt/c/Users/gvnik/hpc-llm-serving
python3 bench/load_test.py --label smoke --concurrency 1 --min-requests 4 --warmup 0 --out results/smoke.csv
```

The result is at `c:\Users\gvnik\hpc-llm-serving\results\smoke.csv` in Windows.

## Troubleshooting (4 GB GPU)

| Symptom | Fix |
|---|---|
| `CUDA out of memory` or `No available memory for the cache blocks` at startup | `GPU_UTIL=0.9 MAX_MODEL_LEN=1024 MAX_NUM_SEQS=8 EXTRA_ARGS="--enforce-eager" MODEL=Qwen/Qwen2.5-1.5B-Instruct QUANT="" bash serve/start_vllm.sh` (all settings on one line; lowering `GPU_UTIL` reduces the KV cache) |
| Still out of memory | `EXTRA_ARGS="--enforce-eager" bash serve/start_vllm.sh` (skips CUDA graph capture, which uses extra memory) |
| `localhost:8000` not reachable from Windows | WSL2 forwards localhost automatically. Check that the server bound to `0.0.0.0`. |
| `Failed to find C compiler` during startup | Install it: `sudo apt update && sudo apt install -y build-essential`, then restart the server. |
| `vllm: not found` | The venv is not active. Run `source ~/venvs/vllm/bin/activate`. If it still fails, check that `uv pip install -r requirements-serve.txt` finished without errors. |
| Model download fails with 401/403 | Run `huggingface-cli login`, or pick a different model. |

Record your exact package versions after a working install so others can reproduce it:

```bash
uv pip freeze > requirements-lock.txt
```
