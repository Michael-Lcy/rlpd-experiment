#!/usr/bin/env bash
# Recreates the rlpd env from scratch. Large things live on /mnt.
set -euo pipefail
export PIP_CACHE_DIR=/mnt/jessica/cache/pip TMPDIR=/mnt/jessica/tmp
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" /mnt/jessica/rlpd/datasets/d4rl
REPO=/home/jessica/rlpd/cs5180-rlpd
ENV=${ENV:-rlpd}
P=/mnt/jessica/conda/envs/$ENV
source /home/jessica/miniconda3/etc/profile.d/conda.sh
[ -d "$P" ] && { echo "env $ENV already exists at $P; refusing to clobber" >&2; exit 1; }

conda create -y -n $ENV -c conda-forge --override-channels python=3.9
conda activate $ENV

# MuJoCo 2.1.0 inside the env prefix
mkdir -p $TMPDIR/mj && wget -q -O $TMPDIR/mj/mujoco210.tar.gz \
  https://github.com/deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz
tar -xzf $TMPDIR/mj/mujoco210.tar.gz -C $P

conda env config vars set -n $ENV \
  MUJOCO_PY_MUJOCO_PATH=$P/mujoco210 LD_LIBRARY_PATH=$P/mujoco210/bin \
  MUJOCO_PY_FORCE_CPU=1 D4RL_DATASET_DIR=/mnt/jessica/rlpd/datasets/d4rl \
  XLA_PYTHON_CLIENT_PREALLOCATE=false D4RL_SUPPRESS_IMPORT_ERROR=1
conda deactivate; conda activate $ENV

pip install patchelf "numpy<2" "Cython<3" "setuptools<66" "wheel<0.40"
# NOTE: pip is sometimes very slow on large wheels; if a download stalls, retry.
pip install "jax[cuda12_pip]==0.4.13" flax==0.6.11 optax==0.1.7 chex==0.1.82 orbax-checkpoint==0.2.3 \
  tensorflow-probability==0.20.1 "numpy<2" "protobuf<4" "gym==0.23.1" mujoco-py==2.1.2.14 \
  ml_collections tqdm absl-py wandb moviepy imageio "scipy==1.10.1" \
  -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
# pin pip-bundled CUDA libs to 12.1 (jaxlib 0.4.13 is built for cuDNN 8.9; the unpinned extra pulls 12.9/cuDNN 9 and fails)
pip install nvidia-cublas-cu12==12.1.3.1 nvidia-cuda-cupti-cu12==12.1.105 nvidia-cuda-nvcc-cu12==12.1.105 \
  nvidia-cuda-nvrtc-cu12==12.1.105 nvidia-cuda-runtime-cu12==12.1.105 nvidia-cudnn-cu12==8.9.2.26 \
  nvidia-cufft-cu12==11.0.2.54 nvidia-cusolver-cu12==11.4.5.107 nvidia-cusparse-cu12==12.1.0.106 \
  nvidia-nvjitlink-cu12==12.1.105
pip install --only-binary=:all: h5py termcolor click pybullet "mujoco==2.3.7" "dm_control==1.0.14"
# D4RL / mjrl / dmcgym without deps (setup.py would pull dm_control@main etc.)
pip install --no-deps git+https://github.com/Farama-Foundation/D4RL@89141a689b0353b0dac3da5cba60da4b1b16254d \
  git+https://github.com/aravindr93/mjrl@3871d93763d3b49c4741e6daeaebbc605fe140dc \
  git+https://github.com/ikostrikov/dmcgym@777368ca3be4a635b54967111e5ca81ba6b18dbe
pip install "numpy<2" "protobuf<4" "scipy==1.10.1"

# upstream code
[ -d $REPO/third_party/rlpd ] || git clone https://github.com/ikostrikov/rlpd $REPO/third_party/rlpd
git -C $REPO/third_party/rlpd checkout c90fd4baf28c9c9ef40a81460a2e395092844f88
