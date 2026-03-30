"""
setup_and_run.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ONE FILE TO RUN EVERYTHING.

Just change DATASET_ROOT below to match your system, then:
    python setup_and_run.py --step all

Or run individual steps:
    python setup_and_run.py --step check        ← verify dataset
    python setup_and_run.py --step extract      ← extract frames
    python setup_and_run.py --step train_quick  ← quick 100-video test
    python setup_and_run.py --step train_full   ← full training
    python setup_and_run.py --step infer        ← generate submission.csv
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os, sys, platform, subprocess, argparse
from pathlib import Path

# ══════════════════════════════════════════════════════
#  ★  CHANGE THIS TO YOUR ACTUAL PATH  ★
# ══════════════════════════════════════════════════════
if platform.system() == "Windows":
    DATASET_ROOT = Path(r"C:/Users/sameer/Desktop/ml-ware-26-sherlock-files")
elif platform.system() == "Darwin":   # macOS
    DATASET_ROOT = Path.home() / "Desktop" / "ml-ware-26-sherlock-files"
else:                                  # Linux
    DATASET_ROOT = Path.home() / "Desktop" / "ml-ware-26-sherlock-files"
# ══════════════════════════════════════════════════════

PROCESSED_DIR  = Path("processed")      # where extracted frames are saved
CHECKPOINT_DIR = Path("checkpoints")    # where model weights are saved
SUBMISSION_CSV = Path("submission.csv")


def run(cmd: str):
    print(f"\n▶  {cmd}\n")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"❌ Command failed with code {result.returncode}")
        sys.exit(result.returncode)


def step_check():
    """Verify dataset structure before doing anything."""
    print("\n" + "="*55)
    print("  STEP 0 — Checking dataset")
    print("="*55)

    if not DATASET_ROOT.exists():
        print(f"❌  Dataset folder not found:\n    {DATASET_ROOT}")
        print("\n  ► Please edit DATASET_ROOT in setup_and_run.py")
        sys.exit(1)

    train_dir  = DATASET_ROOT / "train"
    test_dir   = DATASET_ROOT / "test"
    labels_f   = DATASET_ROOT / "train_labels.json"

    issues = []
    if not train_dir.exists():  issues.append(f"Missing: {train_dir}")
    if not test_dir.exists():   issues.append(f"Missing: {test_dir}")
    if not labels_f.exists():   issues.append(f"Missing: {labels_f}")

    if issues:
        for i in issues: print(f"❌  {i}")
        sys.exit(1)

    train_vids = list(train_dir.glob("*.mp4"))
    test_vids  = list(test_dir.glob("*.mp4"))

    print(f"✅  Dataset root : {DATASET_ROOT}")
    print(f"✅  Train videos : {len(train_vids)}")
    print(f"✅  Test  videos : {len(test_vids)}")
    print(f"✅  Labels file  : {labels_f}")

    import json
    with open(labels_f) as f:
        labels = json.load(f)
    print(f"✅  Label entries: {len(labels)}")

    if train_vids:
        sample = train_vids[0]
        print(f"\n  Sample train video : {sample.name}")

    if test_vids:
        sample = test_vids[0]
        print(f"  Sample test  video : {sample.name}")

    print("\n✅  Dataset check passed!\n")


def step_extract():
    print("\n" + "="*55)
    print("  STEP 1 — Extracting frames")
    print("="*55)
    run(
        f'python extract_frames.py '
        f'--dataset_dir "{DATASET_ROOT}" '
        f'--output_dir  "{PROCESSED_DIR}" '
        f'--img_size    224'
    )


def step_train_quick():
    print("\n" + "="*55)
    print("  STEP 2a — Quick training (100 videos, 5 epochs)")
    print("="*55)
    run(
        f'python train.py '
        f'--processed_dir "{PROCESSED_DIR}" '
        f'--labels        "{DATASET_ROOT / "train_labels.json"}" '
        f'--limit         100 '
        f'--epochs        5 '
        f'--batch_size    4 '
        f'--max_frames    16 '
        f'--save_dir      "{CHECKPOINT_DIR}"'
    )


def step_train_full():
    print("\n" + "="*55)
    print("  STEP 2b — Full training (all videos, 30 epochs)")
    print("="*55)
    run(
        f'python train.py '
        f'--processed_dir "{PROCESSED_DIR}" '
        f'--labels        "{DATASET_ROOT / "train_labels.json"}" '
        f'--epochs        30 '
        f'--batch_size    8 '
        f'--max_frames    32 '
        f'--save_dir      "{CHECKPOINT_DIR}"'
    )


def step_infer():
    print("\n" + "="*55)
    print("  STEP 3 — Generating submission.csv")
    print("="*55)
    ckpt = CHECKPOINT_DIR / "best_model.pth"
    if not ckpt.exists():
        print(f"❌  Checkpoint not found: {ckpt}")
        print("    Run training first.")
        sys.exit(1)
    run(
        f'python inference.py '
        f'--checkpoint    "{ckpt}" '
        f'--processed_dir "{PROCESSED_DIR}" '
        f'--max_frames    32 '
        f'--output        "{SUBMISSION_CSV}"'
    )
    print(f"\n🎉  Done!  Submission saved to: {SUBMISSION_CSV.resolve()}")


STEPS = {
    "check":       step_check,
    "extract":     step_extract,
    "train_quick": step_train_quick,
    "train_full":  step_train_full,
    "infer":       step_infer,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--step",
        choices=list(STEPS.keys()) + ["all"],
        default="check",
        help="Which step to run"
    )
    args = p.parse_args()

    if args.step == "all":
        step_check()
        step_extract()
        step_train_full()
        step_infer()
    else:
        STEPS[args.step]()


if __name__ == "__main__":
    main()