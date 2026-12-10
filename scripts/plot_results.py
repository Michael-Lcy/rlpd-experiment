"""M4: figures from run outputs (reuses loaders from summarize_results.py).
Usage: python plot_results.py --runs /mnt/jessica/rlpd/runs --sets main,p1,p2 --out results/figures
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from summarize_results import ENVS, NAMES, load_all, fl

# dataviz reference palette (light), one fixed color per method
COL = {"rlpd": "#2a78d6", "sacfd": "#eb6834", "online": "#1baf7a", "rlpd_noln": "#e87ba4",
       "rlpd_prefill": "#6250d6", "rlpd_utd1": "#e34948"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
YL = {"halfcheetah-expert-v0": "Normalized score (D4RL x100)", "antmaze-umaze-v2": "Success rate (%)"}
CLIP = {"antmaze-umaze-v2": (0, 100)}  # success rate in %; band only, HalfCheetah unbounded
BAND = "mean, band = ±1 SD across seeds (sample SD)"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def series(ok, env, method, fn):
    """list of (t, y) per seed; fn(rec) -> (t, y)"""
    return [fn(r) for r in ok if r["env"] == env and r["method"] == method]


def score_fn(r):
    return r["t"], r["s"]


def diag_fn(col, ref):
    def f(r):
        rows = [x for x in r["diag"] if x["ref_set"] == ref]
        return np.array([fl(x["env_steps"]) for x in rows]), np.array([fl(x[col]) for x in rows])
    return f


def draw(ax, ss, method, ls="-", seed_lines=False, label=None, clip=None):
    if not ss:
        return
    n = min(len(y) for _, y in ss)
    t = ss[0][0][:n]; Y = np.array([y[:n] for _, y in ss])
    if seed_lines:
        for y in Y:
            ax.plot(t, y, color=COL[method], lw=0.7, alpha=0.3)
    m = Y.mean(0)
    if len(Y) > 1:
        sd = Y.std(0, ddof=1)
        lo, hi = m - sd, m + sd
        if clip:
            lo, hi = np.clip(lo, *clip), np.clip(hi, *clip)
        ax.fill_between(t, lo, hi, color=COL[method], alpha=0.15, lw=0)
    ax.plot(t, m, color=COL[method], lw=2, ls=ls, label=label or f"{NAMES[method]} (n={len(Y)})")


def finish(ax, env, title=None):
    ax.set_xlabel("Environment steps")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x/1000:.0f}k")
    if title:
        ax.set_title(title, loc="left", fontsize=9, color=INK)


def save(fig, out, name):
    fig.savefig(f"{out}/{name}", dpi=170, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    print("wrote", f"{out}/{name}")


def fig_curves(ok, out, name, methods, suptitle):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, env in zip(axs, ENVS):
        for me in methods:
            draw(ax, series(ok, env, me, score_fn), me, seed_lines=True, clip=CLIP.get(env))
        ax.set_ylabel(YL[env]); finish(ax, env, env)
    h = {l: h for ax in axs for h, l in zip(*ax.get_legend_handles_labels())}
    fig.legend(h.values(), h.keys(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(h), frameon=False, fontsize=8)
    fig.suptitle(f"{suptitle}\n{BAND}; faint thin lines = individual seeds", fontsize=9, color=MUTED, y=1.06)
    save(fig, out, name)


def fig_ln(ok, out):
    cols = [("Score", score_fn, None), ("Q mean (solid=offline refs, dashed=online refs)", None, "q_mean"),
            ("|TD| p95 (solid=offline, dashed=online)", None, "td_abs_p95"),
            ("Ensemble disagreement (solid=offline, dashed=online)", None, "disagreement")]
    fig, axs = plt.subplots(2, 4, figsize=(17, 7))
    for i, env in enumerate(ENVS):
        for j, (ttl, fn, col) in enumerate(cols):
            ax = axs[i, j]
            for me in ["rlpd", "rlpd_noln"]:
                if fn:
                    draw(ax, series(ok, env, me, fn), me, clip=CLIP.get(env))
                else:
                    for ref, ls in [("offline", "-"), ("online", "--")]:
                        draw(ax, series(ok, env, me, diag_fn(col, ref)), me, ls, label=f"{NAMES[me]} {ref}")
            if col == "td_abs_p95":
                ax.set_yscale("log")
            ax.set_ylabel(YL[env] if fn else col); finish(ax, env, f"{env}: {ttl}" if j == 0 else ttl)
            if j == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"LayerNorm ablation: RLPD vs RLPD-no-LN. {BAND}", fontsize=10, color=MUTED)
    fig.tight_layout()
    save(fig, out, "fig2_ln_ablation.png")


def tail_td(r):
    t, y = diag_fn("td_abs_p95", "online")(r)
    return y[t >= r["T"] - 50000].mean()


def fig_stab(ok, out):
    fig, axs = plt.subplots(2, 3, figsize=(15, 7))
    me_list = ["rlpd", "sacfd", "online", "rlpd_noln"]
    for i, env in enumerate(ENVS):
        for j, k in enumerate(["early_auc", "final", "td"]):
            ax = axs[i, j]
            for x, me in enumerate(me_list):
                v = [r["m"][k] if k != "td" else tail_td(r) for r in ok if r["env"] == env and r["method"] == me]
                if not v:
                    continue
                ax.scatter(x + np.linspace(-0.12, 0.12, len(v)) * (len(v) > 1), v, s=45, color=COL[me], edgecolor="#fcfcfb", lw=1.2, zorder=3)
                ax.hlines(np.mean(v), x - 0.3, x + 0.3, color=INK, lw=2, zorder=4)
            ax.set_xticks(range(4)); ax.set_xticklabels([NAMES[m] for m in me_list], rotation=15)
            ax.set_ylabel("|TD| p95, online refs, last 50k" if k == "td" else
                          ("Early AUC (0-100k)" if k == "early_auc" else "Final score") + " - " + ("score" if i == 0 else "success %"))
            ax.set_title(f"{env}: tail |TD| p95 (online refs)" if k == "td" else f"{env}: {k}", loc="left", fontsize=9, color=INK)
    fig.suptitle("Per-seed values (dots) and mean (black bar), one dot per training seed", fontsize=10, color=MUTED)
    fig.tight_layout()
    save(fig, out, "fig3_stability.png")


def main(a):
    os.makedirs(a.out, exist_ok=True)
    recs = load_all(a.runs, a.sets.split(","))
    ok = [r for r in recs if "m" in r]
    print(f"{len(ok)}/{len(recs)} runs usable")
    have = {m for r in ok for m in [r["method"]]}
    if not ok:
        print("no completed runs; nothing to plot"); return
    main4 = ["rlpd", "sacfd", "online", "rlpd_noln"]
    fig_curves(ok, a.out, "fig1_learning_curves.png", [m for m in main4 if m in have], "Learning curves")
    if {"rlpd", "rlpd_noln"} <= have:
        fig_ln(ok, a.out)
    else:
        print("skip fig2: need rlpd and rlpd_noln")
    fig_stab(ok, a.out)
    if have & {"rlpd_prefill", "rlpd_utd1"}:
        fig_curves(ok, a.out, "fig4_extensions.png", [m for m in ["rlpd", "rlpd_prefill", "sacfd", "rlpd_utd1"] if m in have],
                   "Extensions (P1 prefill-matched, P2 UTD1)")
    else:
        print("skip fig4: no p1/p2 data")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="/mnt/jessica/rlpd/runs")
    p.add_argument("--sets", default="main,p1,p2")
    p.add_argument("--out", default="results/figures")
    main(p.parse_args())
