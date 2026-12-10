"""M0 smoke test: checks 1-4. Run: conda run -n rlpd python scripts/smoke_test.py"""
import hashlib, json, os, pathlib
import numpy as np

# 1. JAX on GPU
import jax, jax.numpy as jnp
devs = jax.devices()
assert len(devs) == 2 and all(d.platform == "gpu" for d in devs), devs
y = jax.jit(lambda x: x @ x)(jnp.ones((64, 64)))
assert list(y.devices())[0].platform == "gpu"
print("1 JAX OK", devs, jax.__version__)

# 2. mujoco_py
import mujoco_py
m = mujoco_py.load_model_from_path(os.environ["MUJOCO_PY_MUJOCO_PATH"] + "/model/humanoid.xml")
sim = mujoco_py.MjSim(m)
for _ in range(10):
    sim.step()
print("2 mujoco_py OK", mujoco_py.__version__, "t =", sim.data.time)

# 3/4. envs + datasets
import gym, d4rl

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

manifest = {}
for name in ["halfcheetah-expert-v0", "antmaze-umaze-v2"]:
    env = gym.make(name)
    obs = env.reset()
    n, trunc, term, ret = 0, None, False, 0.0
    done = False
    while not done:
        obs, r, done, info = env.step(env.action_space.sample())
        n += 1; ret += r
        if done:
            trunc = info.get("TimeLimit.truncated", False)
    print(f"3 {name}: obs {env.observation_space.shape} act {env.action_space.shape} "
          f"max_steps {env.spec.max_episode_steps} len {n} done=True "
          f"TimeLimit.truncated={trunc} return {ret:.2f}")
    d = env.get_dataset()
    q = d4rl.qlearning_dataset(env)
    path = env.dataset_filepath
    r = d["rewards"]
    manifest[name] = dict(
        source_url=env.dataset_url, path=path, sha256=sha256(path),
        raw_transitions=int(len(r)), qlearning_transitions=int(len(q["rewards"])),
        obs_dim=int(d["observations"].shape[1]), action_dim=int(d["actions"].shape[1]),
        reward_min=float(r.min()), reward_mean=float(r.mean()), reward_max=float(r.max()),
        terminals=int(d["terminals"].sum()), timeouts=int(d["timeouts"].sum()),
        positive_reward_frac=float((r > 0).mean()),
        env=dict(max_episode_steps=env.spec.max_episode_steps, random_episode_len=n,
                 final_truncated_flag=bool(trunc)),
    )
    print("4", name, json.dumps(manifest[name]))
pathlib.Path("data").mkdir(exist_ok=True)
json.dump(manifest, open("data/manifest.json", "w"), indent=1)
print("ALL OK")
