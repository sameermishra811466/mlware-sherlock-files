cat > README.md << 'EOF'
# MLWARE — Sherlock Files 🔍
### Video Frame Reordering with Deep Learning
**Technex IIT BHU 2026 Competition**

## Problem
Given shuffled video frames, reconstruct the correct chronological order.
Evaluated using Kendall's Tau correlation score.

## Architecture
- **EfficientNet-B0** — extracts visual features from each frame
- **Transformer Encoder** (6 layers, 8 heads) — learns temporal patterns
- **Pairwise Ranking Loss** — directly optimises Kendall Tau

## Results
| Mode | Videos | Epochs | Kendall Tau |
|------|--------|--------|-------------|
| Fast | 500 | 8 | ~0.19 |
| Full | 5611 | 10 | In progress |

## Run
```bash
pip install -r requirements.txt
python extract_frames.py --no_flow --img_size 112
python train.py --epochs 10 --no_flow
python inference.py
```

## Tech Stack
PyTorch · TorchVision · OpenCV · Apple MPS · NumPy
EOF

git add README.md
git commit -m "Add README"
git push
