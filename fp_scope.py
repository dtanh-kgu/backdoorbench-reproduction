#!/usr/bin/env python3
"""Kiem chung nguyen nhan FP lech bai goc.

Ma FP nhanh v1 (2022-2023) dong bang mang truoc khi cat, chi hai lop vua cat duoc tao moi
(layer4[1].conv2 va linear) nen chi hai lop do duoc tinh chinh. Ma hien hanh goi
last_net.requires_grad_() nen tinh chinh toan mang. Script giu nguyen moi thu khac, chi doi
pham vi tinh chinh, chay tren mo hinh co cua hau seed 0 voi 3 cach lay 5% anh sach.

  python fp_scope.py --models <thu muc chua badnet_p10_s0/model.pt> --out results_fp_scope
"""
import argparse, os, shutil, subprocess, sys, threading, time
from pathlib import Path
from run_experiments import setup

OLD = "        last_net.requires_grad_()\n"
NEW = """        import os as _os
        if _os.environ.get("FP_SCOPE") == "last":
            last_net.requires_grad_(False)
            last_net.layer4[1].conv2.requires_grad_(True)
            last_net.linear.requires_grad_(True)
        else:
            last_net.requires_grad_()
        logging.info("FP_SCOPE trainable: %s", [n for n, p in last_net.named_parameters() if p.requires_grad])
"""


def patch(bb):
    f = bb / "defense" / "fp.py"; s = f.read_text()
    if "FP_SCOPE" not in s:
        assert s.count(OLD) == 1
        f.write_text(s.replace(OLD, NEW))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True); ap.add_argument("--work", default="work"); ap.add_argument("--out", default="results_fp_scope")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--max_hours", type=float, default=1.9)
    a = ap.parse_args()
    import torch
    t0, work, out = time.time(), Path(a.work).resolve(), Path(a.out).resolve()
    work.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    bb = setup(work); patch(bb); fail = []

    def run(gpu, att):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1", TQDM_DISABLE="1", PYTHONWARNINGS="ignore", FP_SCOPE="last")
        def py(log, *c):
            with open(log, "w") as f:
                r = subprocess.run([sys.executable, *map(str, c)], cwd=bb, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            print(f"[{(time.time()-t0)/60:.1f} phut]", log, r, flush=True)
            if r: fail.append(str(log)); print("".join(open(log, errors="ignore").readlines()[-15:]), flush=True)
            return r == 0
        rec = f"{att}_p10_s0"; pt = bb / "record" / rec / "attack_result.pt"
        # tao lai du lieu dau doc (cung seed) roi thay bang trong so da huan luyen 100 epoch
        if not py(out / f"{rec}_prepare.log", f"attack/{att}.py", "--yaml_path", "./config/attack/prototype/cifar10.yaml", "--random_seed", 0,
                  "--amp", True, "--num_workers", 2, "--save_folder_name", rec, "--pratio", 0.1, "--epochs", 1): return
        m = next(p for p in Path(a.models).rglob("model.pt") if p.parent.name == rec)
        d = torch.load(pt, map_location="cpu", weights_only=False)
        w = torch.load(m, map_location="cpu", weights_only=False); assert w.keys() == d["model"].keys()
        d["model"] = w; torch.save(d, pt)
        for s in a.seeds:
            if time.time() - t0 > a.max_hours * 3600: print("het gio", rec, s); return
            o = out / f"{rec}__fp_last_r{s}"; o.mkdir(exist_ok=True); src = bb / "record" / rec / "defense" / "fp"
            if src.exists(): shutil.rmtree(src)
            if py(o / "stdout.log", "defense/fp.py", "--result_file", rec, "--dataset", "cifar10", "--yaml_path", "./config/defense/fp/cifar10.yaml",
                  "--random_seed", s, "--num_workers", 2):
                for f in src.rglob("*"):
                    if f.suffix in (".csv", ".txt", ".log"): shutil.copy(f, o / f.name)
                (o / "DONE").touch()

    n = max(1, torch.cuda.device_count())
    if n > 1:
        ts = [threading.Thread(target=run, args=(i % n, x)) for i, x in enumerate(("badnet", "blended"))]
        [t.start() for t in ts]; [t.join() for t in ts]
    else:
        run(0, "badnet"); run(0, "blended")
    sys.exit(bool(fail))


if __name__ == "__main__":
    main()
