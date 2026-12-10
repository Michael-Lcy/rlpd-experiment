# RLPD reproduction — experiment code (CS 5180)

Code used for the experiment runs of the RLPD (Ball et al., 2023) reproduction.
Extracted from the course project repo; results, report and paper live there.

## Layout

| Path | Role |
|---|---|
| `scripts/train.py` | One training run = one (env, method, seed). Imports `third_party/rlpd` unmodified. |
| `scripts/run_queue.py` | Queue runner: runs `train.py` jobs on the GPUs (`--set main/p1/p2/dev`). |
| `scripts/smoke_test.py` | M0 environment checks (JAX GPU, mujoco_py, D4RL envs, datasets). |
| `scripts/check_m1.py` | M1 semantic checks (presets, samplers, critic-loss reproduction). |
| `scripts/summarize_results.py` | Per-seed metrics, means/SD, paired differences → CSV. |
| `scripts/plot_results.py` | Figures from run outputs. |
| `env/setup_env.sh`, `env/requirements.lock.txt` | Recreate the conda env `rlpd`. |
| `data/manifest.json` | D4RL dataset URLs, paths and sha256. |
| `third_party/rlpd` | Official RLPD, submodule pinned at `c90fd4baf28c9c9ef40a81460a2e395092844f88`. |

## Usage

```bash
git clone --recurse-submodules <this repo>
bash env/setup_env.sh            # paths inside are machine-specific (/mnt/jessica/...)

# env `rlpd`
python scripts/smoke_test.py
python scripts/check_m1.py
python scripts/run_queue.py --set main --per_gpu 4 --timeout_h 6   # 24 runs
python scripts/run_queue.py --set p1 --per_gpu 1 --timeout_h 6     # P1, 6 runs
python scripts/run_queue.py --set p2 --per_gpu 1 --timeout_h 6     # P2, 6 runs

# analysis env (Python 3.11, numpy, matplotlib)
python scripts/summarize_results.py --out results
python scripts/plot_results.py --out results/figures
```

Run outputs default to `/mnt/jessica/rlpd/runs/<set>/<env>/<method>/seed_<n>/` (`--out_root` / `--runs` to change).

## Use of LLM assistance

An LLM was used to help with:

- automated environment setup (`env/setup_env.sh`)
- writing the training job scheduler (`scripts/run_queue.py`)
- writing the JAX-related code
- automated verification (`scripts/smoke_test.py`, `scripts/check_m1.py`)
