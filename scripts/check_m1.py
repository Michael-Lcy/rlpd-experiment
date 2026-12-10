"""M1 acceptance checks (asserts). Run: conda run --no-capture-output -n rlpd python scripts/check_m1.py"""
import csv, glob, hashlib, json, math, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, gym, jax
import flax.serialization as ser
from train import (preset, Sampler, KEYS, mask_fn, make_env, quiet_reset, evaluate, q_diag, SACLearner, reward_shift)

OUT = "/mnt/jessica/rlpd/runs"
AM, HC = "antmaze-umaze-v2", "halfcheetah-expert-v0"
MAIN = ["rlpd", "sacfd", "online", "rlpd_noln"]
t_start = time.time()
shutil.rmtree(f"{OUT}/check", ignore_errors=True)

# kick off the integration runs first (they take longest), check units while they train
RUNS = [(HC, "rlpd", 4), (HC, "rlpd_noln", 4), (AM, "sacfd", 4), (AM, "rlpd", 4), (AM, "online", 2)]
child_env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                 OPENBLAS_NUM_THREADS="1", TMPDIR="/mnt/jessica/rlpd/tmp")
procs = []
os.makedirs(f"{OUT}/check", exist_ok=True)
for i, (e, m, n) in enumerate(RUNS):
    log = open(f"{OUT}/check/{e}_{m}.log", "w")
    cmd = [sys.executable, f"{HERE}/train.py", "--env", e, "--method", m, "--seed", "7", "--run_set", "check",
           "--max_steps", "3000", "--warmup", "2000", "--eval_interval", "1000", "--ckpt_interval", "1000",
           "--eval_episodes", str(n), "--out_root", OUT]
    procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(child_env, CUDA_VISIBLE_DEVICES=str(i % 2))))

# ---- 1. presets
base = dict(actor_lr=3e-4, critic_lr=3e-4, temp_lr=3e-4, discount=0.99, tau=0.005, init_temperature=1.0,
            critic_weight_decay=None)
def expect(env, method):
    am, ent = env == AM, {HC: -3.0, AM: -4.0}[env]
    if method == "sacfd":
        return dict(base, hidden_dims=(256, 256), num_qs=2, critic_layer_norm=False, backup_entropy=True, target_entropy=ent)
    return dict(base, hidden_dims=(256, 256, 256) if am else (256, 256), num_qs=10, num_min_qs=1 if am else 2,
                critic_layer_norm=method != "rlpd_noln", backup_entropy=not am, target_entropy=ent)
UTD = dict(rlpd=20, sacfd=1, online=20, rlpd_noln=20)
SAMP = dict(rlpd="symmetric", sacfd="prefilled", online="online", rlpd_noln="symmetric")
for e in (HC, AM):
    for m in MAIN:
        kw, utd, s = preset(e, m)
        assert kw == expect(e, m), (e, m, kw)
        assert (utd, s) == (UTD[m], SAMP[m])
    for m, utd, s in (("rlpd_prefill", 20, "prefilled"), ("rlpd_utd1", 1, "symmetric")):
        kw, u2, s2 = preset(e, m)
        assert kw == preset(e, "rlpd")[0] and (u2, s2) == (utd, s)
print("1 presets ok")

# ---- fake datasets: row identity encoded in observations[:,0]
def fake(n, off):
    rs = np.random.default_rng(0)
    d = dict(observations=np.zeros((n, 3), np.float32), next_observations=np.zeros((n, 3), np.float32),
             actions=np.zeros((n, 2), np.float32), rewards=rs.integers(0, 2, n).astype(np.float32),
             masks=np.ones(n, np.float32))
    d["observations"][:, 0] = np.arange(n) + (0 if off else 1e6)
    return d
class DS:
    def __init__(s, n, off): s.dataset_dict, s.n = fake(n, off), n
    def __len__(s): return s.n
def sha(ds): return hashlib.sha256(b"".join(ds.dataset_dict[k].tobytes() for k in sorted(ds.dataset_dict))).hexdigest()

ds, rp, Bsz = DS(1000, True), DS(500, False), 256
before = (sha(ds), sha(rp))
# ---- 2/3/5. symmetric / online / reward shift
for mode in ("symmetric", "online"):
    for shift in (-1.0, 0.0):
        sm = Sampler(mode, ds, rp, Bsz, 20, np.random.default_rng(1), shift)
        b, is_off = sm.sample()
        marked = b["observations"][:, 0] >= 1e5
        assert (is_off == ~marked).all()
        for i in range(20):  # the learner's own slicing (sac_learner.py:261-264)
            sl = slice(Bsz * i, Bsz * (i + 1))
            assert marked[sl].sum() == (128 if mode == "symmetric" else 256)
            assert is_off[sl].sum() == (128 if mode == "symmetric" else 0)
        if mode == "online":
            assert marked.all() and not is_off.any()
        stored = np.where(marked, rp.dataset_dict["rewards"][np.clip(b["observations"][:, 0] - 1e6, 0, 499).astype(int)],
                          ds.dataset_dict["rewards"][np.clip(b["observations"][:, 0], 0, 999).astype(int)])
        assert (b["rewards"] == stored + shift).all()
        assert np.isin(b["rewards"], (-1, 0) if shift else (0, 1)).all()
        assert b["rewards"].dtype == np.float32 and all(b[k].dtype == np.float32 for k in KEYS)
assert (sha(ds), sha(rp)) == before
print("2/3/5 symmetric, online, reward shift ok")

# ---- 4. prefilled frequencies
ds3, rp1 = DS(3, True), DS(1, False)
sm = Sampler("prefilled", ds3, rp1, Bsz, 20, np.random.default_rng(2), 0.0)
obs0 = np.concatenate([sm.sample()[0]["observations"][:, 0] for _ in range(8)])  # 40960 draws
for v in (0.0, 1.0, 2.0, 1e6):
    assert abs((obs0 == v).mean() - 0.25) < 0.01, v
print("4 prefilled ok")

# ---- 6. masks
assert [mask_fn(False, {}), mask_fn(True, {"TimeLimit.truncated": True}), mask_fn(True, {}),
        mask_fn(True, {"TimeLimit.truncated": False})] == [1, 1, 0, 0]
h = make_env(HC); quiet_reset(h); n, d = 0, False
while not d:
    _, _, d, info = h.step(h.action_space.sample()); n += 1
assert n == 1000 and mask_fn(d, info) == 1.0
e = make_env(AM); inner = e.unwrapped.wrapped_env; inner.seed(1); np.random.seed(1); quiet_reset(e)
inner.set_target_goal(tuple(inner.get_xy()))
_, r, d, info = e.step(np.zeros(8, np.float32))
assert r == 1 and d and mask_fn(d, info) == 0.0
print("6 masks ok")

# ---- 7. q_diag vs learner critic loss
rng = np.random.default_rng(0)
for env_, m, od, ad in ((HC, "rlpd", 17, 6), (AM, "rlpd", 29, 8), (HC, "sacfd", 17, 6)):
    kw = preset(env_, m)[0]
    osp, asp = gym.spaces.Box(-np.inf, np.inf, (od,), np.float32), gym.spaces.Box(-1, 1, (ad,), np.float32)
    agent = SACLearner.create(0, osp, asp, **kw)
    bt = dict(observations=rng.normal(size=(Bsz, od)).astype(np.float32), actions=rng.uniform(-1, 1, (Bsz, ad)).astype(np.float32),
              rewards=rng.normal(size=Bsz).astype(np.float32), masks=(rng.random(Bsz) > .1).astype(np.float32),
              next_observations=rng.normal(size=(Bsz, od)).astype(np.float32))
    for _ in range(3):
        agent, _ = agent.update(bt, 1)
    qs, y, _ = q_diag(agent, bt, agent.rng)
    mine = float(((qs - y) ** 2).mean())
    _, info = agent.update(bt, 1)
    assert abs(mine - float(info["critic_loss"])) <= 1e-3 * abs(mine), (env_, m, mine, float(info["critic_loss"]))
print("7 q_diag ok")

# ---- 8. eval isolation (AntMaze, 2 episodes)
envs = [make_env(AM) for _ in range(2)]
agent = SACLearner.create(0, envs[0].observation_space, envs[0].action_space, **preset(AM, "rlpd")[0])
np.random.seed(5); g0 = np.random.get_state()
r1 = evaluate(agent, envs, AM, 3)
g1 = np.random.get_state()
assert g0[0] == g1[0] and (g0[1] == g1[1]).all() and g0[2:] == g1[2:]
r2 = evaluate(agent, envs, AM, 3)
assert (r1["returns"] == r2["returns"]).all() and (r1["lengths"] == r2["lengths"]).all()
res = []
for _ in range(2):
    inner = envs[0].unwrapped.wrapped_env; inner.seed(42); np.random.seed(42)
    res.append((quiet_reset(envs[0]).copy(), tuple(inner.target_goal)))
assert (res[0][0] == res[1][0]).all() and res[0][1] == res[1][1]
print("8 eval isolation ok")

# ---- integration
def rows(path):
    return list(csv.DictReader(open(path)))
def d_(e, m): return f"{OUT}/check/{e}/{m}/seed_7"
for p in procs:
    p.wait()
res = {}
for (e, m, n), p in zip(RUNS, procs):
    d = d_(e, m)
    assert p.returncode == 0, (e, m, open(f"{OUT}/check/{e}_{m}.log").read()[-3000:])
    md, cfg = json.load(open(f"{d}/metadata.json")), json.load(open(f"{d}/config.json"))
    assert md["status"] == "completed"
    summ = rows(f"{d}/eval_summary.csv")
    assert [int(r["env_steps"]) for r in summ] == [0, 1000, 2000, 3000]
    eps = rows(f"{d}/eval_episodes.csv")
    by = {t: [(r["episode_return"], r["episode_length"]) for r in eps if int(r["env_steps"]) == t] for t in (0, 1000, 2000, 3000)}
    assert len(by[0]) == n and by[0] == by[1000] == by[2000]
    utd = cfg["utd"]
    assert md["env_steps"] == md["replay_size"] == 3000
    assert (md["critic_updates"], md["actor_updates"], md["temp_updates"]) == (utd * 1000, 1000, 1000)
    frac = float(rows(f"{d}/train_metrics.csv")[-1]["offline_frac_cum"])
    if m in ("rlpd", "rlpd_noln"): assert frac == 0.5
    elif m == "online": assert frac == 0.0
    else: assert abs(frac - cfg["N_off"] / (cfg["N_off"] + 3000)) < 0.01
    for f in ("train_metrics", "eval_episodes", "eval_summary", "diagnostics"):
        for r in rows(f"{d}/{f}.csv"):
            for k, v in r.items():
                try: x = float(v)
                except ValueError: continue
                assert math.isfinite(x), (d, f, k, v)
    # reload final agent, re-evaluate, must reproduce logged t=3000 eval exactly
    envs = [make_env(e) for _ in range(n)]
    tmpl = SACLearner.create(7, envs[0].observation_space, envs[0].action_space, **preset(e, m)[0])
    ag = ser.from_bytes(tmpl, open(f"{d}/checkpoints/agent_0003000.msgpack", "rb").read())
    rr = evaluate(ag, envs, e, 7)
    assert [(str(float(x)), str(int(y))) for x, y in zip(rr["returns"], rr["lengths"])] == \
        [(str(float(a)), str(int(b))) for a, b in by[3000]], (e, m)
    res[(e, m)] = (md["warmup_sha256"], md["refsets_sha256"])
for e in (HC, AM):
    s = {v for (ee, _), v in res.items() if ee == e}
    assert len(s) == 1, (e, s)
print("integration ok")
print(f"M1 CHECKS PASSED ({time.time() - t_start:.0f}s)")
