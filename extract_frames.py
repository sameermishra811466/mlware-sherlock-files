

import cv2
import json
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

DATASET_DIR = Path.home() / "Desktop" / "ml-ware-26-sherlock-files"


def extract_frames_from_video(video_path: str, img_size: int) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros((1, img_size, img_size, 3), dtype=np.uint8)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (img_size, img_size))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return np.array(frames, dtype=np.uint8) if frames else \
           np.zeros((1, img_size, img_size, 3), dtype=np.uint8)


def compute_optical_flow(frames: np.ndarray) -> np.ndarray:
    T, H, W, _ = frames.shape
    flows = []
    for i in range(T - 1):
        gray1 = cv2.cvtColor(frames[i],   cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(frames[i+1], cv2.COLOR_RGB2GRAY)
        flow  = cv2.calcOpticalFlowFarneback(
            gray1, gray2, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mag    = np.clip(mag / 20.0, 0, 1).astype(np.float16)
        flows.append(mag[..., np.newaxis])
    if not flows:
        return np.zeros((1, H, W, 1), dtype=np.float16)
    return np.array(flows, dtype=np.float16)


def process_split(dataset_dir: Path, output_dir: Path, split: str,
                  compute_flow: bool, img_size: int):
    video_dir  = dataset_dir / split
    frames_dir = output_dir / split / "frames"
    flow_dir   = output_dir / split / "flow"
    frames_dir.mkdir(parents=True, exist_ok=True)
    if compute_flow:
        flow_dir.mkdir(parents=True, exist_ok=True)

    if not video_dir.exists():
        print(f"⚠  Skipping '{split}' — not found: {video_dir}"); return

    videos = sorted(video_dir.glob("*.mp4"))
    print(f"\n[{split}]  {len(videos)} videos  →  {frames_dir.parent}")

    skipped = 0
    for vf in tqdm(videos, desc=split):
        frames_out = frames_dir / f"{vf.stem}.npy"
        flow_out   = flow_dir   / f"{vf.stem}.npy"
        done = frames_out.exists() and (not compute_flow or flow_out.exists())
        if done:
            skipped += 1; continue

        frames = extract_frames_from_video(str(vf), img_size)
        np.save(str(frames_out), frames)

        if compute_flow:
            np.save(str(flow_out), compute_optical_flow(frames))

    print(f"  ✅  Extracted: {len(videos)-skipped}  Skipped (cached): {skipped}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", type=str, default=str(DATASET_DIR))
    p.add_argument("--output_dir",  type=str, default="processed")
    p.add_argument("--splits",      nargs="+", default=["train", "test"])
    p.add_argument("--img_size",    type=int,  default=112,
                   help="Frame size (112=small/fast, 224=better quality)")
    p.add_argument("--no_flow",     action="store_true",
                   help="Skip optical flow (saves disk space)")
    args = p.parse_args()

    dataset_dir  = Path(args.dataset_dir).expanduser().resolve()
    output_dir   = Path(args.output_dir).resolve()
    compute_flow = not args.no_flow

    # Estimate disk usage
    est_gb = (args.img_size ** 2 * 3 * 75 * 5611) / 1e9  # rough estimate
    print(f"\n📂  Dataset : {dataset_dir}")
    print(f"💾  Output  : {output_dir}")
    print(f"🖼  ImgSize : {args.img_size}x{args.img_size}")
    print(f"🌊  Flow    : {'YES' if compute_flow else 'NO'}")
    print(f"💿  Est. disk: ~{est_gb:.1f} GB for train frames")

    if not dataset_dir.exists():
        print(f"\n❌  Dataset not found: {dataset_dir}"); exit(1)

    for split in args.splits:
        process_split(dataset_dir, output_dir, split, compute_flow, args.img_size)

    if "train" in args.splits:
        labels_file = dataset_dir / "train_labels.json"
        if labels_file.exists():
            with open(labels_file) as f:
                labels = json.load(f)
            missing = [v for v in labels
                       if not (output_dir/"train"/"frames"/f"{v}.npy").exists()]
            if missing:
                print(f"⚠  Missing npy for {len(missing)} videos")
            else:
                print(f"\n✅  All {len(labels)} train videos ready!")

    print(f"\n🎉  Done → {output_dir}")


if __name__ == "__main__":
    main()