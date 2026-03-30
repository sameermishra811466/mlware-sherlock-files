

import json
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def make_transforms(img_size: int, augment: bool):
    """Build transforms that work with any image size."""
    ops = [transforms.ToPILImage()]
    if augment:
        ops += [
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        ]
    ops += [
        transforms.Resize((img_size, img_size)),   # just resize, no crop
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    return transforms.Compose(ops)

# Default transforms — will be overridden per-dataset based on actual frame size
train_transform = make_transforms(112, augment=True)
val_transform   = make_transforms(112, augment=False)


class SherlockDataset(Dataset):
    def __init__(self, processed_dir, labels_path, split="train",
                 max_frames=32, transform=None, use_flow=True):

        # Support both new structure (split/frames/) and old flat (split/)
        new_frames_dir = Path(processed_dir) / split / "frames"
        old_frames_dir = Path(processed_dir) / split

        if new_frames_dir.exists():
            self.frames_dir = new_frames_dir
            self.flow_dir   = Path(processed_dir) / split / "flow"
        else:
            self.frames_dir = old_frames_dir
            self.flow_dir   = None

        self.max_frames = max_frames
        self.split      = split
        self.use_flow   = use_flow and self.flow_dir is not None and self.flow_dir.exists()

        self.video_ids = sorted([p.stem for p in self.frames_dir.glob("*.npy")])

        # Auto-detect image size from first frame file
        if self.video_ids:
            sample = np.load(str(self.frames_dir / f"{self.video_ids[0]}.npy"),
                             mmap_mode='r')
            detected_size = sample.shape[1]  # H dimension
        else:
            detected_size = 112

        # Build transforms matched to actual frame size
        if transform is not None:
            self.transform = transform
        else:
            self.transform = make_transforms(detected_size, augment=(split=="train"))

        self.labels = {}
        if labels_path is not None:
            with open(labels_path) as f:
                self.labels = json.load(f)

        print(f"  Dataset [{split}]: {len(self.video_ids)} videos, "
              f"img_size={detected_size}, flow={self.use_flow}")

    def _sample_indices(self, T: int) -> np.ndarray:
        if T >= self.max_frames:
            return np.linspace(0, T - 1, self.max_frames, dtype=int)
        return np.concatenate([np.arange(T),
                                np.full(self.max_frames - T, T - 1)])

    def _make_label(self, video_id: str, idxs: np.ndarray) -> torch.Tensor:
        full_order = self.labels[video_id]
        T = len(full_order)
        rank = np.zeros(T, dtype=np.float32)
        for r, pos in enumerate(full_order):
            pos = max(0, min(int(pos), T - 1))
            rank[pos] = r
        if T > 1:
            rank /= (T - 1)
        return torch.tensor(rank[np.clip(idxs, 0, T - 1)], dtype=torch.float32)

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        vid    = self.video_ids[idx]
        frames = np.load(str(self.frames_dir / f"{vid}.npy"))
        T      = len(frames)
        idxs   = self._sample_indices(T)

        sampled    = frames[idxs]
        rgb_tensor = torch.stack([self.transform(f) for f in sampled])

        # Flow (zeros if not available)
        flow_tensor = torch.zeros(self.max_frames, 1,
                                  rgb_tensor.shape[2], rgb_tensor.shape[3])
        if self.use_flow and self.flow_dir is not None:
            flow_path = self.flow_dir / f"{vid}.npy"
            if flow_path.exists():
                import cv2
                flow_all  = np.load(str(flow_path))
                T_flow    = len(flow_all)
                flow_idxs = np.clip(idxs, 0, T_flow - 1)
                H, W      = rgb_tensor.shape[2], rgb_tensor.shape[3]
                resized   = []
                for fm in flow_all[flow_idxs]:
                    fm_r = cv2.resize(fm[..., 0], (W, H))[np.newaxis]
                    resized.append(torch.tensor(fm_r, dtype=torch.float32))
                flow_tensor = torch.stack(resized)

        if self.split == "train" and vid in self.labels:
            label = self._make_label(vid, idxs)
        else:
            label = torch.zeros(self.max_frames)

        return rgb_tensor, flow_tensor, label, vid