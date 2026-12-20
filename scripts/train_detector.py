"""Fine-tune RF-DETR Nano (rfdetr 1.13.2, Apache 2.0) for 2 classes: crane, module.

Machine limits on this laptop (16 GB, 8 cores, Apple GPU via MPS):
  * resolution 384, batch 2 with gradient accumulation 4 (effective batch 8),
    multi-scale resizing off; batch 4 ran out of memory in an earlier project;
  * torch and OpenMP capped at 4 threads; run under `nice`;
  * a watchdog thread reads macOS `memory_pressure` every 15 s and stops the run if
    free memory falls below 22 %.
Training must run outside a restricted macOS sandbox, or the Apple GPU is not visible.

Usage:
  nice -n 10 python -I scripts/train_detector.py --dataset data/det_smoke --out runs/det_smoke --epochs 1
  nice -n 10 python -I scripts/train_detector.py --dataset data/det_holdout_C --out runs/det_C --epochs 10
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")            # before torch is imported
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Folder with the COCO-pretrained RF-DETR Nano weights (set LIFTLOG_WEIGHTS_DIR; default
# runs/weights/ in this project). The runs here reused a copy already on the laptop.
WEIGHTS = Path(os.environ.get("LIFTLOG_WEIGHTS_DIR", str(ROOT / "runs" / "weights")))


def free_memory_percent():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    return int(re.search(r"free percentage: (\d+)%", out).group(1))


def start_memory_watchdog(log_path, min_free=22, every_s=15):
    def watch():
        lowest = 100
        while True:
            free = free_memory_percent()
            lowest = min(lowest, free)
            with open(log_path, "a") as log:
                log.write(f"{time.strftime('%H:%M:%S')} free={free}% lowest={lowest}%\n")
            if free < min_free:
                print(f"\n[watchdog] free memory {free}% < {min_free}%: stopping", flush=True)
                os._exit(3)
            time.sleep(every_s)
    threading.Thread(target=watch, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--resolution", type=int, default=384)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # The pretrained Nano checkpoint is already on disk in the sibling project; copy it into
    # this project's runs/weights and point RF_HOME there so nothing is downloaded.
    local = ROOT / "runs" / "weights"
    local.mkdir(parents=True, exist_ok=True)
    if not (local / "rf-detr-nano.pth").exists():
        shutil.copy2(WEIGHTS / "rf-detr-nano.pth", local / "rf-detr-nano.pth")
    os.environ["RF_HOME"] = str(local)   # rfdetr resolves "rf-detr-nano.pth" in RF_HOME

    import torch
    torch.set_num_threads(4)
    from rfdetr import RFDETRNano

    start_memory_watchdog(ROOT / "runs" / "logs" / "memory_watch.log")
    model = RFDETRNano()
    started = time.time()
    model.train(dataset_dir=str(Path(args.dataset).resolve()), output_dir=str(out.resolve()),
                epochs=args.epochs, batch_size=args.batch_size, grad_accum_steps=args.grad_accum,
                resolution=args.resolution, device=args.device, num_workers=args.num_workers,
                multi_scale=False, tensorboard=False, progress_bar=True)
    minutes = (time.time() - started) / 60
    print(f"\ntraining wall time: {minutes:.1f} min", flush=True)
    (out / "wall_time_minutes.txt").write_text(f"{minutes:.2f}\n")


if __name__ == "__main__":
    main()
