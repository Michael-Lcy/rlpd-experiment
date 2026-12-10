"""Tiny queue runner: runs train.py jobs, `per_gpu` at a time on each GPU."""
import argparse, concurrent.futures as cf, json, os, queue, random, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
AM, HC = "antmaze-umaze-v2", "halfcheetah-expert-v0"
MAIN = ["rlpd", "sacfd", "online", "rlpd_noln"]


def build(name):
    if name == "dev":
        return [(e, m, 99) for e in (AM, HC) for m in MAIN]
    if name == "main":
        out = []
        for s in (0, 1, 2):
            for e in (AM, HC):
                ms = MAIN[:]
                random.Random(f"{e}-{s}").shuffle(ms)
                out += [(e, m, s) for m in ms]
        return out
    m = "rlpd_prefill" if name == "p1" else "rlpd_utd1"
    return [(e, m, s) for e in (AM, HC) for s in (0, 1, 2)]


def read_md(d):
    try:
        return json.load(open(f"{d}/metadata.json"))
    except Exception:
        return None


def set_status(d, status, reason):
    md = read_md(d) or {}
    md.update(status=status, failure_reason=reason)
    with open(f"{d}/metadata.json.tmp", "w") as f:
        json.dump(md, f, indent=1)
    os.replace(f"{d}/metadata.json.tmp", f"{d}/metadata.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True, choices=["dev", "main", "p1", "p2"])
    p.add_argument("--per_gpu", type=int, required=True)
    p.add_argument("--timeout_h", type=float, required=True)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--max_steps", type=int)
    p.add_argument("--out_root", default="/mnt/jessica/rlpd/runs")
    a = p.parse_args()
    max_steps = a.max_steps or (10000 if a.set == "dev" else None)
    specs = build(a.set)
    os.makedirs(f"{a.out_root}/{a.set}", exist_ok=True)
    with open(f"{a.out_root}/{a.set}/queue.json", "w") as f:
        json.dump([dict(env=e, method=m, seed=s) for e, m, s in specs], f, indent=1)

    slots = queue.Queue()
    for g in a.gpus.split(","):
        for _ in range(a.per_gpu):
            slots.put(g)

    def job(spec):
        env_, method, seed = spec
        d = f"{a.out_root}/{a.set}/{env_}/{method}/seed_{seed}"
        md = read_md(d)
        if md and md.get("status") in ("completed", "failed"):  # numerical failure is a result: no retry
            return spec, "skipped:" + md["status"], None
        gpu = slots.get()
        try:
            if os.path.exists(d):
                k = 1
                while os.path.exists(f"{d}.attempt{k}"):
                    k += 1
                os.rename(d, f"{d}.attempt{k}")
            os.makedirs(d)
            cmd = [sys.executable, f"{HERE}/train.py", "--env", env_, "--method", method, "--seed", str(seed),
                   "--run_set", a.set, "--out_root", a.out_root] + (["--max_steps", str(max_steps), "--warmup", str(min(5000, max_steps * 2 // 3))] if max_steps else [])
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TMPDIR="/mnt/jessica/rlpd/tmp")
            t0, rc, timed_out = time.time(), None, False
            with open(f"{d}/stdout.log", "w") as log:
                try:
                    rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=a.timeout_h * 3600).returncode
                except subprocess.TimeoutExpired:
                    timed_out = True
            md = read_md(d)
            if timed_out or md is None or (rc != 0 and md.get("status") == "running"):
                set_status(d, "interrupted", "timeout" if timed_out else f"exit code {rc}")
            md = read_md(d)
            r = (spec, md["status"], time.time() - t0)
            print(f"done {env_} {method} s{seed} gpu{gpu}: {md['status']} rc={rc} {r[2]:.0f}s", flush=True)
            return r
        finally:
            slots.put(gpu)

    os.makedirs("/mnt/jessica/rlpd/tmp", exist_ok=True)
    with cf.ThreadPoolExecutor(slots.qsize()) as ex:
        results = list(ex.map(job, specs))
    print(f"\n{'env':24}{'method':14}{'seed':5}{'status':20}wall_s")
    for (e, m, s), st, w in results:
        print(f"{e:24}{m:14}{s:<5}{st:20}{'' if w is None else round(w)}")


if __name__ == "__main__":
    main()
