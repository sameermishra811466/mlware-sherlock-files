

import csv
import numpy as np
import torch
import cv2
from pathlib import Path
from torchvision import transforms
from tqdm import tqdm

from model import SherlockModel

# ══════════════════════════════════════════
PROCESSED_DIR = Path("processed")
CHECKPOINT    = Path("checkpoints") / "best_model.pth"
OUTPUT_CSV    = Path("submission.csv")
TTA_RUNS      = 3    # Test-Time Augmentation: avg over N samplings
# ══════════════════════════════════════════

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

rgb_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def get_device():
    if torch.backends.mps.is_available():
        print("🍎  Apple MPS"); return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    print("💻  CPU"); return torch.device("cpu")


def load_model(device):
    if not CHECKPOINT.exists():
        print(f"❌  No checkpoint: {CHECKPOINT}")
        print("    Run python train.py first"); exit(1)

    ckpt = torch.load(CHECKPOINT, map_location=device)
    a    = ckpt.get("args", {})

    model = SherlockModel(
        d_model=a.get("d_model",     512),
        nhead=a.get("nhead",         8),
        num_layers=a.get("num_layers", 6),
        dropout=a.get("dropout",     0.1),
        max_seq_len=a.get("max_frames", 24),
        pretrained=False,
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"✅  Loaded  (epoch {ckpt.get('epoch','?')}, tau={ckpt.get('val_tau',0):.4f})")
    return model, int(a.get("max_frames", 24))


def sample_indices(T: int, max_frames: int, offset: int = 0) -> np.ndarray:
    """Sample max_frames indices with optional offset for TTA diversity."""
    if T >= max_frames:
        idxs = np.linspace(0, T - 1, max_frames, dtype=int)
        if offset > 0:
            shift = min(offset, T // (max_frames * 2))
            idxs  = np.clip(idxs + shift, 0, T - 1)
    else:
        idxs = np.concatenate([np.arange(T), np.full(max_frames - T, T - 1)])
    return idxs


def predict_video(frames_npy: np.ndarray, flow_npy, model, device, max_frames: int) -> list:
    """
    Predict correct frame order using TTA (multiple samplings, averaged scores).
    Returns list of actual frame positions in the corrupted video.
    """
    T         = len(frames_npy)
    all_scores = np.zeros(T, dtype=np.float64)
    all_counts = np.zeros(T, dtype=np.int32)

    for run in range(TTA_RUNS):
        idxs    = sample_indices(T, max_frames, offset=run * 2)
        sampled = frames_npy[idxs]

        rgb_tensor = torch.stack([rgb_transform(f) for f in sampled]).unsqueeze(0).to(device)

        # Flow
        if flow_npy is not None:
            T_flow     = len(flow_npy)
            flow_idxs  = np.clip(idxs, 0, T_flow - 1)
            flow_sampled = flow_npy[flow_idxs]   # (F, H, W, 1)
            resized_flows = []
            for fm in flow_sampled:
                fm_r = cv2.resize(fm[..., 0], (224, 224))[np.newaxis]
                resized_flows.append(torch.tensor(fm_r, dtype=torch.float32))
            flow_tensor = torch.stack(resized_flows).unsqueeze(0).to(device)
        else:
            flow_tensor = None

        with torch.no_grad():
            scores = model(rgb_tensor, flow_tensor).squeeze(0).cpu().numpy()

        if device.type == "mps":
            torch.mps.empty_cache()

        # Accumulate scores for sampled positions
        for i, frame_pos in enumerate(idxs):
            if frame_pos < T:
                all_scores[frame_pos] += scores[i]
                all_counts[frame_pos] += 1

    # Average scores
    mask = all_counts > 0
    all_scores[mask] /= all_counts[mask]
    # Frames not sampled get median score
    if (~mask).any():
        all_scores[~mask] = np.median(all_scores[mask]) if mask.any() else 0.5

    # Sort by score → chronological order
    return np.argsort(all_scores).tolist()


def main():
    device        = get_device()
    model, max_frames = load_model(device)

    frames_dir = PROCESSED_DIR / "test" / "frames"
    flow_dir   = PROCESSED_DIR / "test" / "flow"

    # Fallback for old flat structure
    if not frames_dir.exists():
        frames_dir = PROCESSED_DIR / "test"
        flow_dir   = None

    npy_files = sorted(frames_dir.glob("*.npy"))
    print(f"Found {len(npy_files)} test videos")
    print(f"TTA runs: {TTA_RUNS} (averaging {TTA_RUNS} samplings per video)")

    if not npy_files:
        print("❌  No test .npy files. Run python extract_frames.py --splits test"); exit(1)

    predictions = {}

    for npy_path in tqdm(npy_files, desc="Inference"):
        vid    = npy_path.stem
        frames = np.load(str(npy_path))   # (T, H, W, 3)

        flow = None
        if flow_dir and (flow_dir / f"{vid}.npy").exists():
            flow = np.load(str(flow_dir / f"{vid}.npy"))

        order = predict_video(frames, flow, model, device, max_frames)
        predictions[vid] = order

    # Write CSV
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id", "order"])
        for vid, order in sorted(predictions.items()):
            writer.writerow([vid, " ".join(map(str, order))])

    print(f"\n🎉  submission.csv → {OUTPUT_CSV.resolve()}")
    print(f"    {len(predictions)} videos predicted")

    # Show sample rows
    print(f"\n  Sample output:")
    with open(OUTPUT_CSV) as f:
        for i, row in enumerate(f):
            if i > 3: break
            print(f"    {row.strip()[:80]}")

    print(f"\n  Upload to: https://www.kaggle.com/competitions/ml-ware-26-sherlock-files")


if __name__ == "__main__":
    main()