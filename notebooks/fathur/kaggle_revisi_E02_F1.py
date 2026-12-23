# Runner Kaggle (GPU T4 x2, Internet on): E02 s43-44 dan F1 s42-44, dua run paralel (satu per GPU).
# Tempel sebagai satu cell. Dataset: khanfashee/nih-chest-x-ray-14-224x224-resized.
# Aman dijalankan ulang: run yang sudah punya metrics.json dilewati, tidak ditimpa.
import os, queue, shutil, subprocess, threading, time
from pathlib import Path

COMMIT = "5590099"
W = Path("/kaggle/working")
REPO, OUT, CKPT = W / "repo", W / "results", W / "checkpoints"
RUNS = ["E02_T1_asl_densenet121_s43", "F1_T1_asl_bilinear_s42", "E02_T1_asl_densenet121_s44",
        "F1_T1_asl_bilinear_s43", "F1_T1_asl_bilinear_s44"]
if not REPO.exists():
    subprocess.run(["git", "clone", "-q", "https://github.com/ferriprasetya/fp-biomed-kel9.git", str(REPO)], check=True)
    subprocess.run(["git", "checkout", "-q", COMMIT], cwd=REPO, check=True)
IMG = next(Path(r) / "images-224" for r, d, _ in os.walk("/kaggle/input") if "images-224" in d)
IMG = IMG / "images-224" if (IMG / "images-224").is_dir() else IMG
OUT.mkdir(exist_ok=True)


def train(run, gpu, *extra):
    cmd = ["python", "-m", "common.train", "--config", f"configs/fathur/{run}.yaml", "--out", str(OUT),
           "--ckpt_dir", str(CKPT), "--set", f"image_dir={IMG}", *extra]
    with open(W / f"stdout_{'smoke_' if extra else ''}{run}.txt", "w") as f:
        return subprocess.run(cmd, cwd=REPO, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}, stdout=f,
                              stderr=subprocess.STDOUT).returncode


# Smoke F1 (2% data, 1 epoch) sebelum memakai kuota penuh
rc = train(RUNS[1], 0, "frac=0.02", "epochs=1", "n_boot=10", "run_id=SMOKE_F1_T1_asl_bilinear_s42")
print("smoke rc", rc, (W / f"stdout_smoke_{RUNS[1]}.txt").read_text()[-600:], flush=True)
assert rc == 0
todo = queue.Queue()
for r in RUNS:
    todo.put(r)


def worker(gpu):
    while True:
        try:
            run = todo.get_nowait()
        except queue.Empty:
            return
        if not (OUT / run / "metrics.json").is_file():
            print(time.strftime("%H:%M"), "mulai", run, "gpu", gpu, flush=True)
            rc = train(run, gpu)
            print(time.strftime("%H:%M"), "selesai", run, "rc", rc, flush=True)
            print((W / f"stdout_{run}.txt").read_text()[-400:], flush=True)
            if rc:
                continue
        shutil.make_archive(str(W / f"{run}_results"), "zip", OUT, run)


threads = [threading.Thread(target=worker, args=(g,)) for g in (0, 1)]
[t.start() for t in threads]
[t.join() for t in threads]
print("SEMUA SELESAI", sorted(p.name for p in W.glob("*_results.zip")))
