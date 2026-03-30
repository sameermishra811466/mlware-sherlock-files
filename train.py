

import argparse, json, random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

from dataset import SherlockDataset, train_transform, val_transform
from model   import SherlockModel
from losses  import CombinedRankLoss, kendall_tau_batch

# ══════════════════════════════════════════
DATASET_DIR    = Path.home() / "Desktop" / "ml-ware-26-sherlock-files"
LABELS_PATH    = DATASET_DIR / "train_labels.json"
PROCESSED_DIR  = Path("processed")
CHECKPOINT_DIR = Path("checkpoints")
# ══════════════════════════════════════════


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.backends.mps.is_available():
        print("🍎  Apple MPS (Metal GPU)")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("⚡  CUDA GPU")
        return torch.device("cuda")
    print("💻  CPU")
    return torch.device("cpu")


def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device, accum_steps):
    model.train()
    total = 0.0
    optimizer.zero_grad()

    for step, (rgb, flow, labels, _) in enumerate(tqdm(loader, desc="Train", leave=False)):
        rgb    = rgb.to(device)
        flow   = flow.to(device)
        labels = labels.to(device)

        loss = loss_fn(model(rgb, flow), labels) / accum_steps
        loss.backward()

        if (step + 1) % accum_steps == 0:
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if device.type == "mps":
                torch.mps.empty_cache()

        total += loss.item() * accum_steps

    # Final remainder step
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step(); scheduler.step(); optimizer.zero_grad()

    return total / len(loader)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss, total_tau, n = 0.0, 0.0, 0
    for rgb, flow, labels, _ in tqdm(loader, desc="Val  ", leave=False):
        rgb, flow, labels = rgb.to(device), flow.to(device), labels.to(device)
        pred = model(rgb, flow)
        total_loss += loss_fn(pred, labels).item()
        total_tau  += kendall_tau_batch(
            pred.argsort(dim=1).cpu(), labels.argsort(dim=1).cpu()
        )
        n += 1
        if device.type == "mps":
            torch.mps.empty_cache()
    return total_loss / len(loader), total_tau / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick",       action="store_true")
    p.add_argument("--fast",        action="store_true")
    p.add_argument("--medium",      action="store_true")
    p.add_argument("--epochs",      type=int,   default=15)
    p.add_argument("--batch_size",  type=int,   default=2)
    p.add_argument("--max_frames",  type=int,   default=24)
    p.add_argument("--accum_steps", type=int,   default=4)
    p.add_argument("--lr",          type=float, default=5e-4)
    p.add_argument("--limit",       type=int,   default=None,
                   help="Limit number of training videos (e.g. --limit 1000)")
    p.add_argument("--no_flow",     action="store_true",
                   help="Disable optical flow (use if flow not extracted yet)")
    args = p.parse_args()

    # ── Mode setup ────────────────────────────────────────────────────────────
    if args.quick:
        args.epochs=10; args.batch_size=2; args.max_frames=16; args.accum_steps=2
        limit=100
        print("🧪  Quick: 100 videos, 10 epochs")
    elif args.fast:
        args.epochs=8; args.batch_size=2; args.max_frames=16; args.accum_steps=4
        limit=500
        print("⚡  Fast: 500 videos, 8 epochs (~1 hr)")
    elif args.medium:
        args.epochs=10; args.batch_size=2; args.max_frames=24; args.accum_steps=4
        limit=2060
        print("🔥  Medium: 2060 videos, 10 epochs (~3-4 hrs)")
    elif args.limit:
        limit=args.limit
        print(f"🎯  Custom: {args.limit} videos, {args.epochs} epochs")
    else:
        limit=None
        print(f"🏋  Full: ALL videos, {args.epochs} epochs (overnight)")

    use_flow = not args.no_flow
    print(f"🌊  Optical flow: {'ON' if use_flow else 'OFF'}")

    set_seed(42)
    device = get_device()

    # ── Dataset ───────────────────────────────────────────────────────────────
    full_ds = SherlockDataset(
        processed_dir=str(PROCESSED_DIR),
        labels_path=str(LABELS_PATH),
        split="train",
        max_frames=args.max_frames,
        transform=train_transform,
        use_flow=use_flow,
    )
    if limit:
        full_ds = torch.utils.data.Subset(
            full_ds, list(range(min(limit, len(full_ds))))
        )

    val_size   = max(1, int(0.1 * len(full_ds)))
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(
        full_ds, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    print(f"Train: {train_size}  |  Val: {val_size}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=0, pin_memory=False)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = SherlockModel(
        d_model=512, nhead=8, num_layers=6,
        dropout=0.1, max_seq_len=args.max_frames,
        pretrained=True,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total_params:,}")

    # ── Optimizer: OneCycleLR for faster convergence ──────────────────────────
    # 3 param groups: backbone (low lr), flow encoder, transformer (high lr)
    optimizer = AdamW([
        {"params": model.rgb_encoder.parameters(),    "lr": args.lr * 0.05},
        {"params": model.flow_encoder.parameters(),   "lr": args.lr * 0.5},
        {"params": model.temporal_model.parameters(), "lr": args.lr},
    ], weight_decay=1e-4)

    total_steps = (len(train_loader) // args.accum_steps) * args.epochs
    scheduler   = OneCycleLR(
        optimizer,
        max_lr=[args.lr * 0.05, args.lr * 0.5, args.lr],
        total_steps=total_steps + args.epochs,  # small buffer
        pct_start=0.1,       # warmup = 10% of training
        anneal_strategy="cos",
        div_factor=10,
        final_div_factor=100,
    )

    loss_fn = CombinedRankLoss(alpha=0.2)  # 80% pairwise, 20% MSE

    # ── Training loop ─────────────────────────────────────────────────────────
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_tau, history = -1.0, []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss        = train_one_epoch(
            model, train_loader, optimizer, scheduler, loss_fn, device, args.accum_steps
        )
        val_loss, val_tau = evaluate(model, val_loader, loss_fn, device)

        print(f"  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_tau={val_tau:.4f}")
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "val_tau": val_tau})

        if val_tau > best_tau:
            best_tau = val_tau
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optimizer":   optimizer.state_dict(),
                "val_tau":     val_tau,
                "args":        vars(args),
            }, CHECKPOINT_DIR / "best_model.pth")
            print(f"  ✅  Saved best model  (tau={best_tau:.4f})")

        # Also save every 5 epochs as backup
        if epoch % 5 == 0:
            torch.save(model.state_dict(),
                       CHECKPOINT_DIR / f"model_epoch{epoch}.pth")

    torch.save(model.state_dict(), CHECKPOINT_DIR / "final_model.pth")
    with open(CHECKPOINT_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n🎉  Training done!  Best Kendall Tau: {best_tau:.4f}")
    print(f"    Next: python inference.py")

    # Score guidance
    if best_tau < 0.3:
        print("    ℹ️   Try: python train.py --medium  for better score")
    elif best_tau < 0.5:
        print("    ℹ️   Try: python train.py  (overnight) for best score")
    elif best_tau > 0.7:
        print("    🏆  Excellent score!")


if __name__ == "__main__":
    main()