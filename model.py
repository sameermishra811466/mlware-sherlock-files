

import ssl
import torch
import torch.nn as nn
from torchvision import models

ssl._create_default_https_context = ssl._create_unverified_context


# ─── RGB Stream (EfficientNet-B0) ────────────────────────────────────────────

class RGBEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        base = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )
        self.encoder = nn.Sequential(base.features, base.avgpool)
        self.out_dim = 1280

    def forward(self, x):
        return self.encoder(x).flatten(1)   # (B*T, 1280)


# ─── Flow Stream (Lightweight CNN) ───────────────────────────────────────────

class FlowEncoder(nn.Module):
    """Small CNN to encode optical flow maps (1-channel input)."""
    def __init__(self):
        super().__init__()
        self.out_dim = 128
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        return self.net(x).flatten(1)       # (B*T, 128)


# ─── Temporal Transformer ────────────────────────────────────────────────────

class TemporalTransformer(nn.Module):
    def __init__(self, in_dim, d_model=512, nhead=8, num_layers=6,
                 dropout=0.1, max_seq_len=64):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_embed = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.rank_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        h   = self.input_proj(x) + self.pos_embed(pos)
        h   = self.transformer(h)
        return self.rank_head(h).squeeze(-1)    # (B, T)


# ─── Full Dual-Stream Model ───────────────────────────────────────────────────

class SherlockModel(nn.Module):
    """
    Dual-stream: RGB appearance + Optical flow motion → Transformer → rank
    """

    def __init__(self, d_model=512, nhead=8, num_layers=6,
                 dropout=0.1, max_seq_len=64, pretrained=True,
                 # kept for checkpoint compatibility
                 backbone="efficientnet_b0"):
        super().__init__()
        self.rgb_encoder  = RGBEncoder(pretrained=pretrained)
        self.flow_encoder = FlowEncoder()

        fused_dim = self.rgb_encoder.out_dim + self.flow_encoder.out_dim  # 1280+128=1408

        self.temporal_model = TemporalTransformer(
            in_dim=fused_dim, d_model=d_model, nhead=nhead,
            num_layers=num_layers, dropout=dropout, max_seq_len=max_seq_len,
        )

    def forward(self, rgb: torch.Tensor,
                flow: torch.Tensor = None) -> torch.Tensor:
        """
        rgb  : (B, T, 3, H, W)
        flow : (B, T, 1, H, W)  optional
        returns rank_scores : (B, T)
        """
        B, T, C, H, W = rgb.shape

        rgb_feats = self.rgb_encoder(rgb.view(B*T, C, H, W)).view(B, T, -1)

        if flow is not None:
            flow_feats = self.flow_encoder(
                flow.view(B*T, 1, flow.shape[3], flow.shape[4])
            ).view(B, T, -1)
            feats = torch.cat([rgb_feats, flow_feats], dim=-1)
        else:
            # Pad with zeros if no flow available
            pad = torch.zeros(B, T, self.flow_encoder.out_dim, device=rgb.device)
            feats = torch.cat([rgb_feats, pad], dim=-1)

        return self.temporal_model(feats)

    @torch.no_grad()
    def predict_order(self, rgb, flow=None):
        self.eval()
        return self(rgb, flow).argsort(dim=1)


if __name__ == "__main__":
    model = SherlockModel()
    rgb  = torch.randn(2, 16, 3, 224, 224)
    flow = torch.randn(2, 16, 1, 224, 224)
    out  = model(rgb, flow)
    print("Output shape:", out.shape)  # (2, 16)