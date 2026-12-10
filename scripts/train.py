"""RLPD reproduction (M1): one training run = one (env, method, seed).

Imports the official code in third_party/rlpd (never edited). Differences from
upstream train_finetuning.py are listed in experiment_plan.md and noted inline.
"""
import argparse, contextlib, csv, hashlib, io, json, os, random, resource, signal
import socket, subprocess, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
UP = os.path.join(REPO, "third_party", "rlpd")
sys.path.insert(0, UP)

import numpy as np, gym, jax, jax.numpy as jnp
import flax.serialization as ser
import d4rl, d4rl.gym_mujoco, d4rl.locomotion
from configs import rlpd_config, sac_config
from rlpd.agents import SACLearner
from rlpd.data import ReplayBuffer
from rlpd.data.d4rl_datasets import D4RLDataset
from rlpd.networks import subsample_ensemble
from rlpd.wrappers import wrap_gym

ACT_DIM = {"halfcheetah-expert-v0": 6, "antmaze-umaze-v2": 8}
KEYS = ("observations", "actions", "rewards", "masks", "next_observations")
B, W_DEFAULT = 256, 5000


# ---------------------------------------------------------------- presets
def preset(env, method):
    """-> (SACLearner.create kwargs, utd, sampler mode)."""
    am = env.startswith("antmaze")
    cfg = (sac_config if method == "sacfd" else rlpd_config).get_config().to_dict()
    cfg.pop("model_cls")
    cfg["target_entropy"] = -ACT_DIM[env] / 2
    if method == "rlpd_noln":
        cfg["critic_layer_norm"] = False
    if am and method != "sacfd":
        cfg.update(hidden_dims=(256, 256, 256), num_min_qs=1, backup_entropy=False)
    utd = 1 if method in ("sacfd", "rlpd_utd1") else 20
    sampler = dict(rlpd="symmetric", sacfd="prefilled", online="online", rlpd_noln="symmetric",
                   rlpd_prefill="prefilled", rlpd_utd1="symmetric")[method]
    return cfg, utd, sampler


def reward_shift(env):
    return -1.0 if env.startswith("antmaze") else 0.0


# ---------------------------------------------------------------- env helpers
def quiet_reset(env):
    with contextlib.redirect_stdout(io.StringIO()):  # AntMaze prints "Target Goal" on every reset
        return env.reset()


def make_env(name):
    with contextlib.redirect_stdout(io.StringIO()):
        e = gym.make(name)
    return wrap_gym(e, rescale_actions=True)


def mask_fn(done, info):
    # upstream (train_finetuning.py:159) tests key presence; gym 0.23.1 sets the key to `not done`
    return 0.0 if done and not info.get("TimeLimit.truncated", False) else 1.0


# ---------------------------------------------------------------- sampler
class Sampler:
    """Own RNG; reads dataset arrays directly. Returns (batch, is_off) of length utd*B.

    symmetric/online: every utd minibatch (learner slices contiguously,
    sac_learner.py:261-264) holds exactly B/2 (or 0) offline rows.
    prefilled: uniform over offline+online, equal in distribution to a replay
    prefilled with the offline data."""

    def __init__(self, mode, ds, replay, B, utd, rng, shift):
        self.mode, self.ds, self.replay, self.B, self.utd, self.rng, self.shift = mode, ds, replay, B, utd, rng, shift
        self.cum_off = self.cum_n = self.win_off = self.win_n = 0

    def sample(self):
        B, u = self.B, self.utd
        off, on = self.ds.dataset_dict, self.replay.dataset_dict
        n_off, n_on = len(self.ds), len(self.replay)
        batch = {}
        if self.mode == "prefilled":
            idx = self.rng.integers(n_off + n_on, size=u * B)
            is_off = idx < n_off
            for k in KEYS:
                x = np.empty((u * B,) + off[k].shape[1:], np.float32)
                x[is_off] = off[k][idx[is_off]]
                x[~is_off] = on[k][idx[~is_off] - n_off]
                batch[k] = x
        else:
            k_off = 0 if self.mode == "online" else B // 2
            i_off = self.rng.integers(n_off, size=u * k_off)
            i_on = self.rng.integers(n_on, size=u * (B - k_off))
            for k in KEYS:
                sh = off[k].shape[1:]
                parts = [off[k][i_off].reshape(u, k_off, *sh), on[k][i_on].reshape(u, B - k_off, *sh)]
                batch[k] = np.concatenate(parts, 1).reshape(u * B, *sh).astype(np.float32, copy=False)
            is_off = np.concatenate([np.ones((u, k_off), bool), np.zeros((u, B - k_off), bool)], 1).reshape(-1)
        batch["rewards"] = batch["rewards"] + np.float32(self.shift)  # new array; stored data untouched
        n = int(is_off.sum())
        self.cum_off += n; self.win_off += n; self.cum_n += u * B; self.win_n += u * B
        return batch, is_off

    def take_window(self):
        f = self.win_off / max(self.win_n, 1)
        self.win_off = self.win_n = 0
        return f


# ---------------------------------------------------------------- evaluation
def evaluate(agent, envs, env_name, train_seed):
    """Batched lockstep eval; episode j seeded 100000+1000*seed+j; global np.random restored.

    env.seed() doesn't seed AntMaze physics (ProxyEnv has no seed) and reset(seed=) raises;
    AntMaze goals come from global np.random (maze_env.py:253-262), hence both seeds below."""
    n, am = len(envs), env_name.startswith("antmaze")
    g = np.random.get_state()
    try:
        obs = np.zeros((n,) + envs[0].observation_space.shape, np.float32)
        for j, e in enumerate(envs):
            es = 100000 + 1000 * train_seed + j
            e.unwrapped.wrapped_env.seed(es); np.random.seed(es)
            obs[j] = quiet_reset(e)
        ret, length = np.zeros(n), np.zeros(n, int)
        succ, run = np.zeros(n, bool), np.ones(n, bool)
        while run.any():
            a = agent.eval_actions(obs)  # always full shape -> compiles once
            for j in np.flatnonzero(run):
                o, r, d, _ = envs[j].step(a[j])
                obs[j] = o; ret[j] += r; length[j] += 1; succ[j] |= r > 0; run[j] = not d
    finally:
        np.random.set_state(g)
    if am:
        assert (succ == (ret > 0)).all() and np.isin(ret, (0, 1)).all()
    return dict(returns=ret, lengths=length, success=succ if am else None)


# ---------------------------------------------------------------- Q diagnostics
@jax.jit
def q_diag(agent, b, key):
    """Mirrors update_critic's RNG split order (sac_learner.py:196-241), so with key=agent.rng
    mean((qs-y)^2) equals the learner's critic_loss. b['rewards'] already shifted."""
    dist = agent.actor.apply_fn({"params": agent.actor.params}, b["next_observations"])
    k, key = jax.random.split(key); na = dist.sample(seed=k)
    k, key = jax.random.split(key); tp = subsample_ensemble(k, agent.target_critic.params, agent.num_min_qs, agent.num_qs)
    k, key = jax.random.split(key)
    nq = agent.target_critic.apply_fn({"params": tp}, b["next_observations"], na, True, rngs={"dropout": k}).min(0)
    y = b["rewards"] + agent.discount * b["masks"] * nq
    if agent.backup_entropy:
        y = y - agent.discount * b["masks"] * agent.temp.apply_fn({"params": agent.temp.params}) * dist.log_prob(na)
    qs = agent.critic.apply_fn({"params": agent.critic.params}, b["observations"], b["actions"])
    pi = agent.actor.apply_fn({"params": agent.actor.params}, b["observations"]).mode()
    return qs, y, agent.critic.apply_fn({"params": agent.critic.params}, b["observations"], pi)


@jax.jit
def params_finite(agent):
    leaves = jax.tree_util.tree_leaves((agent.actor.params, agent.critic.params, agent.temp.params))
    return jnp.all(jnp.stack([jnp.isfinite(x).all() for x in leaves]))


def diag_stats(qs, y, qpi):
    q, p = qs.mean(0), qpi.mean(0)
    td = np.abs(qs - y[None]).ravel()
    aq = np.abs(q)
    return dict(q_mean=q.mean(), q_std=q.std(), q_min=q.min(), q_max=q.max(),
                q_abs_p95=np.percentile(aq, 95), q_abs_p99=np.percentile(aq, 99),
                disagreement=qs.std(0).mean(), pi_q_mean=p.mean(), pi_q_std=p.std(),
                y_p5=np.percentile(y, 5), y_p50=np.percentile(y, 50), y_p95=np.percentile(y, 95),
                td_abs_mean=td.mean(), td_abs_p50=np.percentile(td, 50),
                td_abs_p95=np.percentile(td, 95), td_abs_p99=np.percentile(td, 99))


def make_refs(ds, replay, W, rng, shift):
    i_off = rng.choice(len(ds), 1024, replace=False)
    i_on = rng.choice(W, 1024, replace=False)
    refs = {}
    for name, src, idx in (("offline", ds.dataset_dict, i_off), ("online", replay.dataset_dict, i_on)):
        refs[name] = {k: np.asarray(src[k][idx], np.float32) for k in KEYS}
        refs[name]["rewards"] = refs[name]["rewards"] + np.float32(shift)
    return refs


def sha_arrays(arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- io helpers
def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(path + ".tmp", path)


def csv_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def gpu_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            p, m = line.split(",")
            if int(p) == os.getpid():
                return float(m)
    except Exception:
        pass
    return None


def git_info(path):
    h = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", path, "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    return h, dirty


class Nonfinite(Exception):
    pass


# ---------------------------------------------------------------- run
def run(a, d, md, save_md):
    T, W, env_name, method, seed = a.max_steps, a.warmup, a.env, a.method, a.seed
    am = env_name.startswith("antmaze")
    kwargs, utd, mode = preset(env_name, method)
    shift = reward_shift(env_name)
    t_start = time.time()

    train_env = make_env(env_name)
    eval_envs = [make_env(env_name) for _ in range(a.eval_episodes)]
    ds = D4RLDataset(train_env)
    replay = ReplayBuffer(train_env.observation_space, train_env.action_space, T)
    agent = SACLearner.create(seed, train_env.observation_space, train_env.action_space, **kwargs)

    # seed AFTER construction (create() samples the spaces), so streams don't depend on construction
    s = [int(x) for x in np.random.SeedSequence(seed).generate_state(6)]
    train_env.unwrapped.wrapped_env.seed(s[0])
    train_env.action_space.seed(s[1])  # outer RescaleAction Box; upstream's UniversalSeed never seeds it
    np.random.seed(s[2]); random.seed(seed)  # global np.random draws AntMaze training goals
    sampler = Sampler(mode, ds, replay, B, utd, np.random.default_rng(s[3]), shift)
    ref_rng, diag_key = np.random.default_rng(s[4]), jax.random.PRNGKey(s[5])

    ref_score = {k: float(v) for k, v in zip(("ref_min", "ref_max"), (
        d4rl.infos.REF_MIN_SCORE[env_name], d4rl.infos.REF_MAX_SCORE[env_name]))}
    head, dirty = git_info(UP)
    write_json(f"{d}/config.json", dict(
        env=env_name, method=method, seed=seed, kwargs=kwargs, utd=utd, sampler=mode, B=B, W=W, T=T,
        eval_episodes=a.eval_episodes, eval_interval=a.eval_interval, log_interval=a.log_interval,
        ckpt_interval=a.ckpt_interval, reward_shift=shift, N_off=len(ds), d4rl_ref_scores=ref_score,
        eval_seed_rule="episode j: es = 100000 + 1000*train_seed + j; inner.seed(es); np.random.seed(es)",
        derived_seeds=dict(SeedSequence_state6=s, agent=seed, train_env=s[0], action_space=s[1], np_global=s[2],
                           py_random=seed, sampler=s[3], ref_selection=s[4], diag_key=s[5]),
        upstream_head=head, upstream_dirty=dirty,
        train_py_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), argv=sys.argv))
    md.update(setup_s=time.time() - t_start, eval_wall_s=0.0, checkpoints=[], checkpoint_errors=[])
    os.makedirs(f"{d}/checkpoints", exist_ok=True)

    def save_ckpt(name, obj):
        path = f"{d}/checkpoints/{name}.msgpack"
        try:
            with open(path + ".tmp", "wb") as f:
                f.write(ser.to_bytes(obj))
            os.replace(path + ".tmp", path)
            md["checkpoints"].append(name)
        except Exception as ex:
            msg = f"{name}: {ex!r}"
            md["checkpoint_errors"].append(msg); print("CHECKPOINT ERROR", msg, flush=True)

    def do_eval(t):
        if not bool(params_finite(agent)):
            raise Nonfinite(f"non-finite params at eval t={t}", t)
        t0 = time.time()
        res = evaluate(agent, eval_envs, env_name, seed)
        dt = time.time() - t0
        md["eval_wall_s"] += dt
        r, L = res["returns"], res["lengths"]
        for j in range(len(r)):
            csv_row(f"{d}/eval_episodes.csv", dict(
                run_id=md["run_id"], env=env_name, method=method, train_seed=seed, env_steps=t, episode_index=j,
                eval_seed=100000 + 1000 * seed + j, episode_return=r[j], episode_length=int(L[j]),
                success="" if res["success"] is None else int(res["success"][j])))
        csv_row(f"{d}/eval_summary.csv", dict(
            env_steps=t, n_episodes=len(r), return_mean=r.mean(), return_std=r.std(ddof=1) if len(r) > 1 else "",
            normalized_score=100 * d4rl.get_normalized_score(env_name, r.mean()),
            success_rate=res["success"].mean() if am else "", length_mean=L.mean(), eval_wall_s=dt))
        print(f"[{md['run_id']}] t={t} return={r.mean():.2f}" + (f" success={res['success'].mean():.2f}" if am else ""), flush=True)

    refs = {}
    def do_diag(t):
        key = jax.random.fold_in(diag_key, t)
        fin = bool(params_finite(agent))
        for name, b in refs.items():
            qs, y, qpi = jax.device_get(q_diag(agent, b, key))
            csv_row(f"{d}/diagnostics.csv", dict(env_steps=t, ref_set=name, **diag_stats(qs, y, qpi), params_finite=int(fin)))

    def sync_md(t, status="running"):
        md.update(status=status, env_steps=t, replay_size=len(replay), wall_s=time.time() - t_start,
                  peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  critic_updates=int(agent.critic.step), actor_updates=int(agent.actor.step), temp_updates=int(agent.temp.step))
        g = gpu_mb()
        if g is not None:
            md["peak_gpu_mb"] = max(g, md.get("peak_gpu_mb", 0))
        save_md()

    do_eval(0)
    obs = quiet_reset(train_env)
    t, ep_ret, win_rets, n_eps = 0, 0.0, [], 0
    t_loop = t_win = time.time(); ev_win = md["eval_wall_s"]; steps_win = 0
    info = None
    while t < T:
        if t < W:
            act = train_env.action_space.sample()
        else:
            act, agent = agent.sample_actions(obs)
        nobs, r, done, tinfo = train_env.step(act)
        t += 1; ep_ret += r
        replay.insert(dict(observations=obs, actions=act, rewards=r, masks=mask_fn(done, tinfo), dones=done, next_observations=nobs))
        if done:
            win_rets.append(ep_ret); n_eps += 1; ep_ret = 0.0
            obs = quiet_reset(train_env)
        else:
            obs = nobs

        if t > W:
            batch, _ = sampler.sample()
            t0 = time.time()
            agent, info = agent.update(batch, utd)
            cl, al = jax.device_get((info["critic_loss"], info["actor_loss"]))
            if "first_update_s" not in md:
                md["first_update_s"] = time.time() - t0
            if not (np.isfinite(cl) and np.isfinite(al)):
                raise Nonfinite(f"non-finite loss at t={t}: critic={cl} actor={al}", t)
        if t == W:
            md["warmup_wall_s"] = time.time() - t_loop
            md["warmup_sha256"] = sha_arrays([replay.dataset_dict[k][:W] for k in sorted(replay.dataset_dict)])
            refs = make_refs(ds, replay, W, ref_rng, shift)
            np.savez(f"{d}/ref_sets.npz", **{f"{n}_{k}": v for n, b in refs.items() for k, v in b.items()})
            md["refsets_sha256"] = sha_arrays([refs[n][k] for n in sorted(refs) for k in KEYS])
            refs = {n: jax.device_put(b) for n, b in refs.items()}
            t_win = time.time(); ev_win = md["eval_wall_s"]; steps_win = t  # excludes warm-up from steps_per_s
            win_rets = []
        if t > W and t % a.log_interval == 0:
            i = jax.device_get(info)
            now = time.time(); busy = (now - t_win) - (md["eval_wall_s"] - ev_win)
            csv_row(f"{d}/train_metrics.csv", dict(
                env_steps=t, wall_s=now - t_start, steps_per_s=(t - steps_win) / max(busy, 1e-9),
                critic_loss=i["critic_loss"], q_batch=i["q"], actor_loss=i["actor_loss"], entropy=i["entropy"],
                temperature=i["temperature"], temperature_loss=i["temperature_loss"],
                offline_frac_window=sampler.take_window(), offline_frac_cum=sampler.cum_off / max(sampler.cum_n, 1),
                critic_updates=int(agent.critic.step), actor_updates=int(agent.actor.step), temp_updates=int(agent.temp.step),
                train_episodes=n_eps, train_return_mean_window=np.mean(win_rets) if win_rets else ""))
            t_win = now; ev_win = md["eval_wall_s"]; steps_win = t; win_rets = []
        if t % a.eval_interval == 0 or t == T:
            do_eval(t)
            if t >= W:
                do_diag(t)
            save_ckpt(f"actor_{t:07d}", agent.actor.params)
            if t > W:
                md["train_wall_s"] = (time.time() - t_loop) - md.get("warmup_wall_s", 0) - md["eval_wall_s"]
            sync_md(t)
        elif t == W:
            do_diag(t)
        if t % a.ckpt_interval == 0 or t == T:
            save_ckpt(f"agent_{t:07d}", agent)
    md["train_wall_s"] = (time.time() - t_loop) - md.get("warmup_wall_s", 0) - md["eval_wall_s"]
    sync_md(t, "completed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True, choices=list(ACT_DIM))
    p.add_argument("--method", required=True, choices=["rlpd", "sacfd", "online", "rlpd_noln", "rlpd_prefill", "rlpd_utd1"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run_set", required=True)
    p.add_argument("--max_steps", type=int)
    p.add_argument("--warmup", type=int, default=W_DEFAULT)
    p.add_argument("--eval_interval", type=int, default=5000)
    p.add_argument("--eval_episodes", type=int)
    p.add_argument("--log_interval", type=int, default=1000)
    p.add_argument("--ckpt_interval", type=int, default=50000)
    p.add_argument("--out_root", default="/mnt/jessica/rlpd/runs")
    a = p.parse_args()
    am = a.env.startswith("antmaze")
    a.max_steps = a.max_steps or (300000 if am else 250000)
    a.eval_episodes = a.eval_episodes or (100 if am else 10)
    d = f"{a.out_root}/{a.run_set}/{a.env}/{a.method}/seed_{a.seed}"
    os.makedirs(d, exist_ok=True)
    md = dict(run_id=f"{a.run_set}/{a.env}/{a.method}/seed_{a.seed}", status="running", failure_reason=None,
              first_nonfinite_step=None, host=socket.gethostname(), pid=os.getpid(),
              CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"), start_time=time.time())
    save_md = lambda: write_json(f"{d}/metadata.json", md)
    save_md()

    def on_term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    code = 0
    try:
        run(a, d, md, save_md)
    except Nonfinite as ex:
        md.update(status="failed", failure_reason=ex.args[0], first_nonfinite_step=ex.args[1])
        code = 3
    except KeyboardInterrupt:
        md.update(status="interrupted", failure_reason="SIGTERM/KeyboardInterrupt"); code = 130
    except BaseException:
        md.update(status="failed", failure_reason=traceback.format_exc()); code = 1
        print(md["failure_reason"], file=sys.stderr)
    md["end_time"] = time.time()
    md.setdefault("wall_s", md["end_time"] - md["start_time"])
    save_md()
    sys.exit(code)


if __name__ == "__main__":
    main()
