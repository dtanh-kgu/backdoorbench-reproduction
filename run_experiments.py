#!/usr/bin/env python3
"""Chay lai thuc nghiem BackdoorBench (CIFAR-10, PreAct-ResNet18) bang mot lenh.

  python run_experiments.py --seeds 0 1 2            # day du
  python run_experiments.py --seeds 0 --mode bench   # do thoi gian, 2 epoch

Script goi truc tiep cac file goc trong attack/ va defense/ cua BackdoorBench
(commit co dinh), chi ap ban va tuong thich trong patches/. Moi cong viec ghi
log rieng; cong viec da xong thi bo qua khi chay lai.
"""
import argparse, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/SCLBD/BackdoorBench.git"
COMMIT = "f02e3534645f0ee63d6848653062cd6c0d6c400d"


def sh(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def setup(work):
    bb = work / "BackdoorBench"
    if not bb.exists():
        sh(["git", "clone", "--quiet", REPO, bb])
        sh(["git", "checkout", "--quiet", COMMIT], cwd=bb)
        sh(["git", "apply", HERE / "patches" / "compat_torch2_numpy2.patch"], cwd=bb)
    (bb / "record").mkdir(exist_ok=True)
    data = bb / "data" / "cifar10"
    data.mkdir(parents=True, exist_ok=True)
    from torchvision.datasets import CIFAR10
    CIFAR10(str(data), train=True, download=True)
    return bb


def build_jobs(seed, full):
    """Danh sach (ten, phu thuoc, lenh, thu muc ket qua trong record/)."""
    ep = [] if full else ["--epochs", 2]
    jobs = []
    proto = "./config/attack/prototype/cifar10.yaml"

    def attack(name, script, extra, amp=True):
        rec = f"{name}_s{seed}"
        jobs.append(dict(name=rec, dep=None, rec=rec, sub="", cmd=[
            f"attack/{script}.py", "--yaml_path", proto, "--random_seed", seed,
            "--amp", amp, "--num_workers", 2, "--save_folder_name", rec, *extra, *ep]))

    def defense(att, d, tag="", extra=()):
        rec = f"{att}_s{seed}"
        e = [] if full or d in ("anp", "clp") else ["--epochs", 2]
        jobs.append(dict(name=f"{rec}__{d}{tag}", dep=rec, rec=rec, sub=f"defense/{d}", cmd=[
            f"defense/{d}.py", "--result_file", rec, "--dataset", "cifar10",
            "--yaml_path", f"./config/defense/{d}/cifar10.yaml",
            "--random_seed", seed, "--num_workers", 2, *extra, *e]))

    attack("badnet_p10", "badnet", ["--pratio", 0.1])
    attack("blended_p10", "blended", ["--pratio", 0.1])
    if not full:
        attack("badnet_p10_noamp", "badnet", ["--pratio", 0.1], amp=False)
    if full:
        attack("badnet_p1", "badnet", ["--pratio", 0.01])
        attack("blended_p1", "blended", ["--pratio", 0.01])
        attack("clean", "prototype", [])
    for a in ("badnet_p10", "blended_p10"):
        for d in ("ft", "anp", "clp", "fp"):
            defense(a, d)
        if full:                               # mo rong: do nhay cua FT
            defense(a, "ft", "_r01", ["--ratio", 0.01])
            defense(a, "ft", "_r10", ["--ratio", 0.10])
            defense(a, "ft", "_lr05", ["--lr", 0.05])
        else:
            break
    if full:
        for a in ("badnet_p1", "blended_p1"):
            for d in ("ft", "anp", "clp"):
                defense(a, d)
    return jobs


KEEP = (".csv", ".txt", ".log")


def collect(bb, job, out, save_models):
    src = bb / "record" / job["rec"] / job["sub"]
    for f in src.rglob("*"):
        rel = f.relative_to(src)
        if not f.is_file() or (not job["sub"] and rel.parts[0] == "defense"):
            continue
        if f.suffix in KEEP or (save_models and f.name in ("attack_result.pt", "defense_result.pt")):
            if f.name == "attack_result.pt":   # chi giu trong so, bo du lieu
                import torch
                torch.save(torch.load(f, map_location="cpu", weights_only=False)["model"], out / "model.pt")
            else:
                (out / rel.parent).mkdir(parents=True, exist_ok=True)
                shutil.copy(f, out / rel)
    if job["sub"]:
        shutil.rmtree(src)                     # bien the sau dung lai cung thu muc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--mode", choices=["full", "bench"], default="full")
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default="results")
    ap.add_argument("--max_hours", type=float, default=11.0)
    ap.add_argument("--save_models_seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    t0 = time.time()
    work, out = Path(a.work).resolve(), Path(a.out).resolve()
    work.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    bb = setup(work)
    env_txt = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    tag = "s" + "-".join(map(str, a.seeds))
    (out / f"pip_freeze_{tag}.txt").write_text(env_txt)
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    (out / f"hardware_{tag}.json").write_text(json.dumps(dict(
        python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, gpus=gpus,
        cpu_count=os.cpu_count(), commit=COMMIT, mode=a.mode), indent=1))

    jobs = [j for s in a.seeds for j in build_jobs(s, a.mode == "full")]
    state = {j["name"]: "todo" for j in jobs}
    busy, cond, timing = set(), threading.Condition(), []

    def pick():
        for j in jobs:
            if state[j["name"]] != "todo":
                continue
            d = j["dep"]
            if d and state[d] == "fail":
                state[j["name"]] = "skip"; continue
            # cac phong thu cua cung mot mo hinh dung chung thu muc -> chi cam trung ten thu muc
            if (d is None or state[d] == "ok") and (j["rec"], j["sub"]) not in busy:
                return j
        return None

    def worker(gpu):
        while True:
            with cond:
                j = pick()
                while j is None:
                    if not any(v in ("todo", "run") for v in state.values()):
                        return
                    cond.wait(5); j = pick()
                if time.time() - t0 > a.max_hours * 3600:
                    state[j["name"]] = "timeout"; continue
                state[j["name"]] = "run"; key = (j["rec"], j["sub"]); busy.add(key)
            o = out / j["name"]
            r, s = 0, time.time()
            if not (o / "DONE").exists():
                o.mkdir(parents=True, exist_ok=True)
                old = bb / "record" / j["rec"] / j["sub"]
                if old.exists():               # lan chay truoc bi ngat giua chung
                    shutil.rmtree(old)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1", TQDM_DISABLE="1",
                           PYTHONWARNINGS="ignore")
                with open(o / "stdout.log", "w") as f:
                    r = subprocess.run([sys.executable, *map(str, j["cmd"])], cwd=bb, env=env,
                                       stdout=f, stderr=subprocess.STDOUT).returncode
                (o / "command.txt").write_text(" ".join(["python", *map(str, j["cmd"])]))
                if r == 0:
                    try:
                        collect(bb, j, o, j["name"].endswith(f"s{a.save_models_seed}")
                                or f"_s{a.save_models_seed}__" in j["name"])
                        (o / "DONE").write_text(f"{time.time()-s:.0f}s")
                    except Exception as e:
                        r = f"collect: {e!r}"
                if r != 0:
                    print("".join(open(o / "stdout.log", errors="ignore").readlines()[-15:]))
                elif (o / "stdout.log").stat().st_size > 300_000:   # log goc cua BackdoorBench da duoc giu
                    lines = open(o / "stdout.log", errors="ignore").readlines()
                    (o / "stdout.log").write_text("".join(lines[:200] + ["\n...\n"] + lines[-200:]))
            with cond:
                state[j["name"]] = "ok" if r == 0 else "fail"; busy.discard(key)
                timing.append(dict(job=j["name"], gpu=gpu, seconds=round(time.time() - s), status=state[j["name"]]))
                (out / f"timing_{tag}.json").write_text(json.dumps(timing, indent=1))
                print(f"[{(time.time()-t0)/60:6.1f} phut] {timing[-1]}", flush=True)
                cond.notify_all()

    ts = [threading.Thread(target=worker, args=(g,)) for g in range(max(1, len(gpus)))]
    [t.start() for t in ts]; [t.join() for t in ts]
    print(json.dumps(state, indent=1))


if __name__ == "__main__":
    main()
