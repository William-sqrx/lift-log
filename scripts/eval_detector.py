"""Box metrics (COCO mAP) of the fine-tuned detector on the held-out site's test images.

Caveat: the reference boxes are the dataset's keyframe-held tracks (loose, held still
between keyframes) and test images are every 10th second, so neighbouring images are
similar. Treat these numbers as approximate; the lift-log scores are the ones that matter.

Usage:  python -I scripts/eval_detector.py --checkpoint runs/det_C/checkpoint_best_total.pth \
            --dataset data/det_holdout_C --out results/detector_fold_C_960/detector_metrics.json
Must run outside a restricted macOS sandbox for the Apple GPU (MPS) to be visible.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    import rfdetr
    model = rfdetr.from_checkpoint(args.checkpoint)
    metrics = model.evaluate(dataset_dir=str(Path(args.dataset).resolve()), split=args.split, device="mps",
                             batch_size=2, num_workers=2, log_per_class_metrics=True)
    metrics = {k: float(v) for k, v in metrics.items()}
    summary = (Path(args.dataset) / "SUMMARY.txt").read_text()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": args.split, "dataset_summary": summary, "metrics": metrics}, indent=1))
    for k, v in sorted(metrics.items()):
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
