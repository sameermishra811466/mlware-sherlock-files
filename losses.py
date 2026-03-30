

import torch
import torch.nn as nn
import torch.nn.functional as F


class PairwiseRankingLoss(nn.Module):
    """
    For every pair (i,j) where frame i should come before frame j,
    penalise if pred_i >= pred_j.
    Directly optimises pairwise ordering = directly optimises Kendall Tau.
    """
    def __init__(self, margin=0.05):
        super().__init__()
        self.margin = margin

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_i   = pred.unsqueeze(2)    # (B, T, 1)
        pred_j   = pred.unsqueeze(1)    # (B, 1, T)
        target_i = target.unsqueeze(2)
        target_j = target.unsqueeze(1)

        should_before = (target_i < target_j).float()
        loss = F.relu(self.margin + pred_i - pred_j) * should_before
        n    = should_before.sum().clamp(min=1)
        return loss.sum() / n


class MSERankLoss(nn.Module):
    def forward(self, pred, target):
        return F.mse_loss(pred, target)


class CombinedRankLoss(nn.Module):
    """alpha * MSE + (1-alpha) * Pairwise — alpha=0.2 focuses heavily on ordering."""
    def __init__(self, alpha=0.2):
        super().__init__()
        self.alpha    = alpha
        self.mse      = MSERankLoss()
        self.pairwise = PairwiseRankingLoss(margin=0.05)

    def forward(self, pred, target):
        return self.alpha * self.mse(pred, target) + \
               (1 - self.alpha) * self.pairwise(pred, target)


def kendall_tau_batch(pred_order: torch.Tensor, true_order: torch.Tensor) -> float:
    taus = [_kendall_tau(p.tolist(), t.tolist())
            for p, t in zip(pred_order, true_order)]
    return float(sum(taus) / len(taus))


def _kendall_tau(pred: list, true: list) -> float:
    true_rank  = {v: i for i, v in enumerate(true)}
    pred_ranks = [true_rank[v] for v in pred if v in true_rank]
    C = D = 0
    for i in range(len(pred_ranks)):
        for j in range(i + 1, len(pred_ranks)):
            if   pred_ranks[i] < pred_ranks[j]: C += 1
            elif pred_ranks[i] > pred_ranks[j]: D += 1
    total = C + D
    return (C - D) / total if total > 0 else 0.0


if __name__ == "__main__":
    tau = _kendall_tau([2, 4, 3, 1, 0], [2, 3, 4, 1, 0])
    print(f"Kendall Tau (expected 0.8): {tau:.4f}")