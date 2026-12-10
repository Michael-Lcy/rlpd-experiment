"""M4: metrics tables from run outputs. Plan sections 6.3, 6.4, 7, 12.
Usage: python summarize_results.py --runs /mnt/jessica/rlpd/runs --sets main,p1,p2 --out results
"""
import argparse, csv, json, os
import numpy as np

ENVS = ["halfcheetah-expert-v0", "antmaze-umaze-v2"]
T_ENV = {"halfcheetah-expert-v0": 250000, "antmaze-umaze-v2": 300000}
NAMES = {"rlpd": "RLPD", "sacfd": "SACfD", "online": "Online-matched", "rlpd_noln": "RLPD-no-LN",
         "rlpd_prefill": "RLPD-prefill-matched (P1)", "rlpd_utd1": "RLPD-UTD1 (P2)"}
SET_METHODS = {"main": ["rlpd", "sacfd", "online", "rlpd_noln"], "dev": ["rlpd", "sacfd", "online", "rlpd_noln"],
               "p1": ["rlpd_prefill"], "p2": ["rlpd_utd1"]}
SEEDS = {"dev": [99]}  # others: 0,1,2
PAIRS = [("rlpd", "sacfd"), ("rlpd", "online"), ("rlpd", "rlpd_noln"), ("rlpd", "rlpd_prefill"),
         ("rlpd_prefill", "sacfd"), ("rlpd", "rlpd_utd1")]
PAIR_METRICS = ["early_auc", "final", "full_auc"]
METRICS = ["early_auc", "full_auc", "final", "tail", "wall_h", "train_wall_h", "eval_wall_h",
           "critic_updates", "peak_gpu_mb", "peak_rss_mb", "steady_sps"]
DIAG_COLS = ["q_mean", "q_abs_p99", "disagreement", "td_abs_p95"]
THR = 80.0


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fl(x):
    return float(x) if x not in ("", None) else float("nan")


def score(env, rows):
    """S(t) per eval row: HC normalized_score; AM success_rate*100 (checked against normalized_score)."""
    t = np.array([fl(r["env_steps"]) for r in rows])
    if env.startswith("halfcheetah"):
        return t, np.array([fl(r["normalized_score"]) for r in rows])
    s = np.array([fl(r["success_rate"]) for r in rows]) * 100
    assert np.allclose(s, [fl(r["normalized_score"]) for r in rows], atol=1e-6), "AM success*100 != normalized_score"
    return t, s


def auc(t, s, B):
    m = t <= B
    return float(np.trapezoid(s[m], t[m]) / B)


def steps_to_thr(t, s, thr=THR):
    for k in range(len(s) - 1):
        if s[k] >= thr and s[k + 1] >= thr:
            return int(t[k])
    return ">T"


def curve_metrics(t, s, T):
    B = min(T, 100000)
    return dict(early_auc=auc(t, s, B), auc_window=B, full_auc=auc(t, s, T), final=float(s[t == T][0]),
                tail=float(s[t >= T - 50000].mean()), steps_to_thr=steps_to_thr(t, s))


def load_run(root, st, env, method, seed):
    d = f"{root}/{st}/{env}/{method}/seed_{seed}"
    rec = dict(set=st, env=env, method=method, seed=seed, status="missing", note="", path=d)
    if not os.path.isdir(d):
        return rec
    try:
        md = json.load(open(f"{d}/metadata.json"))
        cfg = json.load(open(f"{d}/config.json"))
    except Exception as e:
        rec.update(status="running_or_no_metadata", note=str(e)[:60])
        return rec
    rec.update(status=md.get("status", "unknown"), note=str(md.get("failure_reason") or ""),
               sha=cfg["train_py_sha256"], warm=md.get("warmup_sha256"), T=cfg["T"], md=md, cfg=cfg)
    if rec["status"] != "completed":
        return rec
    t, s = score(env, read_csv(f"{d}/eval_summary.csv"))
    if not np.array_equal(t, np.arange(0, cfg["T"] + 1, 5000)):
        rec.update(status="incomplete_eval", note=f"eval points {len(t)}")
        return rec
    rec.update(t=t, s=s)
    sps = [fl(r["steps_per_s"]) for r in read_csv(f"{d}/train_metrics.csv")][1:]
    m = curve_metrics(t, s, cfg["T"])
    m.update(wall_h=md["wall_s"] / 3600, train_wall_h=(md["wall_s"] - md["setup_s"] - md["warmup_wall_s"] - md["eval_wall_s"]) / 3600,  # not md["train_wall_s"]: train.py subtracts the t=0 eval (run before t_loop) twice, can go negative
              eval_wall_h=md["eval_wall_s"] / 3600,
             critic_updates=md["critic_updates"], peak_gpu_mb=md["peak_gpu_mb"], peak_rss_mb=md["peak_rss_mb"],
             steady_sps=float(np.median(sps)) if sps else float("nan"))
    rec["m"] = m
    rec["diag"] = read_csv(f"{d}/diagnostics.csv")
    return rec


def load_all(root, sets):
    recs = []
    for st in sets:
        for env in ENVS:
            for me in SET_METHODS[st]:
                for sd in SEEDS.get(st, [0, 1, 2]):
                    recs.append(load_run(root, st, env, me, sd))
    return recs


def ms(v, nd=2):
    v = [x for x in v if x == x]
    if not v:
        return ""
    sd = f" ± {np.std(v, ddof=1):.{nd}f}" if len(v) > 1 else ""
    return f"{np.mean(v):.{nd}f}{sd}"


def write_csv(path, rows, cols=None):
    cols = cols or (list(rows[0].keys()) if rows else [])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def md_table(cols, rows):
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]) + "\n"


def main(a):
    os.makedirs(a.out, exist_ok=True)
    sets = a.sets.split(",")
    recs = load_all(a.runs, sets)
    ok = [r for r in recs if "m" in r]
    out = ["# Summary (sets: %s)\n" % a.sets]

    # --- validity
    write_csv(f"{a.out}/runs_status.csv", [dict(r, included="m" in r) for r in recs],
              ["set", "env", "method", "seed", "status", "included", "note"])
    checks = []
    shas = {r["sha"] for r in ok}
    checks.append(("train_py_sha256 identical across included runs", len(shas) <= 1, f"{len(shas)} distinct"))
    bad = []
    for env in ENVS:
        for sd in {r["seed"] for r in ok}:
            w = {r["warm"] for r in ok if r["env"] == env and r["seed"] == sd}
            if len(w) > 1:
                bad.append(f"{env}/seed_{sd}")
    checks.append(("warmup_sha256 identical across methods per (env, seed)", not bad, ", ".join(bad) or "ok"))
    nonc = [r for r in recs if "m" not in r]
    checks.append(("eval points complete (0,5k,..,T) for all expected runs",
                   not [r for r in nonc if r["status"] == "incomplete_eval"],
                   f"{len(ok)}/{len(recs)} runs included"))
    checks.append(("all expected runs completed", not nonc,
                   "; ".join(f"{r['env']}/{r['method']}/s{r['seed']}={r['status']}" for r in nonc) or "ok"))
    out.append("## Validity checks\n")
    out.append(md_table(["check", "result", "detail"], [dict(check=c, result="PASS" if p else "FAIL", detail=d) for c, p, d in checks]))
    out.append(md_table(["set", "env", "method", "seed", "status", "note"], nonc) if nonc else "All expected runs included.\n")

    # --- per-seed
    ps = [dict(set=r["set"], env=r["env"], method=r["method"], seed=r["seed"], **r["m"]) for r in ok]
    write_csv(f"{a.out}/per_seed_metrics.csv", ps)
    write_csv(f"{a.out}/compute_budget.csv", [{k: p[k] for k in ["set", "env", "method", "seed", "wall_h", "train_wall_h",
              "eval_wall_h", "critic_updates", "peak_gpu_mb", "peak_rss_mb", "steady_sps"]} for p in ps])

    # --- aggregates
    agg = []
    for st in sets:
        for env in ENVS:
            for me in SET_METHODS[st]:
                g = [p for p in ps if (p["set"], p["env"], p["method"]) == (st, env, me)]
                if not g:
                    continue
                row = dict(set=st, env=env, method=NAMES[me], n_seeds=len(g), auc_window=g[0]["auc_window"])
                for k in METRICS:
                    row[k] = ms([p[k] for p in g], 1 if k.endswith("_mb") or k == "critic_updates" else 2)
                    row[k + "_per_seed"] = " / ".join(f"{p[k]:.2f}" for p in g)
                th = [p["steps_to_thr"] for p in g]
                row["steps_to_thr"] = f"{sum(x != '>T' for x in th)}/{len(th)} reached" + ("; mean " + ms([x for x in th if x != ">T"], 0) if any(x != ">T" for x in th) else "")
                row["steps_to_thr_per_seed"] = " / ".join(str(x) for x in th)
                agg.append(row)
    write_csv(f"{a.out}/main_results.csv", agg)
    for env in ENVS:
        out.append(f"## Main results: {env} (mean ± SD over seeds, sample SD)\n")
        out.append(md_table(["set", "method", "n_seeds", "early_auc", "full_auc", "final", "tail", "steps_to_thr"],
                            [r for r in agg if r["env"] == env]))
        out.append("Per-seed (seed order) early_auc / final:\n")
        out.append(md_table(["method", "early_auc_per_seed", "final_per_seed"], [r for r in agg if r["env"] == env]))
        out.append("Compute:\n")
        out.append(md_table(["method", "wall_h", "train_wall_h", "eval_wall_h", "critic_updates", "peak_gpu_mb", "peak_rss_mb", "steady_sps"],
                            [r for r in agg if r["env"] == env]))

    # --- paired differences (A - B, same seed label)
    byk = {(p["env"], p["method"], p["seed"]): p for p in ps}
    pr = []
    for env in ENVS:
        for A, B in PAIRS:
            seeds = sorted({s for (e, m, s) in byk if e == env and m == A} & {s for (e, m, s) in byk if e == env and m == B})
            if not seeds:
                continue
            for k in PAIR_METRICS:
                d = [byk[(env, A, s)][k] - byk[(env, B, s)][k] for s in seeds]
                pr.append(dict(env=env, pair=f"{NAMES[A]} - {NAMES[B]}", metric=k, seeds=" ".join(map(str, seeds)),
                               diffs=" / ".join(f"{x:.2f}" for x in d), mean=f"{np.mean(d):.2f}",
                               sign=f"{sum(x > 0 for x in d)}/{len(d)} > 0"))
    write_csv(f"{a.out}/paired_differences.csv", pr)
    out.append("## Paired differences (A - B, per seed label)\n")
    out.append(md_table(["env", "pair", "metric", "seeds", "diffs", "mean", "sign"], pr) if pr else "No pairs available.\n")

    # --- LN diagnostics
    lr = []
    for env in ENVS:
        steps = [50000, 100000, 150000, 200000, T_ENV[env]]
        steps += {r["T"] for r in ok if r["env"] == env} - set(steps)  # dev: T=10000
        for me in ["rlpd", "rlpd_noln", "sacfd", "online"]:
            runs = [r for r in ok if r["env"] == env and r["method"] == me and r["set"] in ("main", "dev")]
            for rs in ["offline", "online"]:
                for st_ in steps:
                    rows = [x for r in runs for x in r["diag"] if x["ref_set"] == rs and int(x["env_steps"]) == st_]
                    if rows:
                        lr.append(dict(env=env, method=NAMES[me], ref_set=rs, env_steps=st_, n=len(rows),
                                       **{c: ms([fl(x[c]) for x in rows], 3) for c in DIAG_COLS}))
    write_csv(f"{a.out}/ln_diagnostics.csv", lr)
    out.append("## LN / Q diagnostics (mean ± SD over seeds)\n")
    out.append(md_table(["env", "method", "ref_set", "env_steps", "n"] + DIAG_COLS, lr) if lr else "No diagnostics at requested steps.\n")

    txt = "\n".join(out)
    open(f"{a.out}/summary.md", "w").write(txt)
    print(txt)


def selftest():
    t = np.arange(0, 100001, 5000)
    s = np.full(len(t), 100.0)
    assert abs(auc(t, s, 100000) - 100) < 1e-9
    s = t / 1000.0  # linear 0..100 -> AUC 50
    assert abs(auc(t, s, 100000) - 50) < 1e-9
    assert steps_to_thr(t, s) == 80000  # 80 at 80k, 85 at 85k
    s2 = s.copy(); s2[-1] = 100; s2[:-1] = 0
    assert steps_to_thr(t, s2) == ">T"  # last point alone cannot qualify
    t3 = np.arange(0, 250001, 5000); s3 = np.where(t3 >= 200000, 10.0, 0.0)
    m = curve_metrics(t3, s3, 250000)
    assert m["tail"] == 10.0 and m["final"] == 10.0 and m["early_auc"] == 0
    assert abs(m["full_auc"] - 2.1) < 1e-9, m  # (0.5*10*5000 + 10*50000) / 250000
    print("selftest OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="/mnt/jessica/rlpd/runs")
    p.add_argument("--sets", default="main,p1,p2")
    p.add_argument("--out", default="results")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    selftest() if a.selftest else main(a)
