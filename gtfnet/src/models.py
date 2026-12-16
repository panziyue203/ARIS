"""Model zoo for GTF-Net driver fatigue recognition.

All temporal modules are causal (prediction at time t reads only frames <= t)
except the explicit `bidirectional` ablation switch.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def make_encoder(pretrained=True):
    try:
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.resnet18(weights=weights)
    except Exception:
        m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Identity()
    return m


class Chomp(nn.Module):
    def __init__(self, chomp):
        super().__init__()
        self.chomp = chomp

    def forward(self, x):
        return x[:, :, : -self.chomp] if self.chomp else x


class CausalConvBlock(nn.Module):
    """Causal dilated conv block: left-pad by 2*dilation, keep length T."""

    def __init__(self, cin, cout, dilation):
        super().__init__()
        self.dilation = dilation
        self.conv = nn.Conv1d(cin, cout, 3, dilation=dilation, padding=0)
        self.norm = nn.GroupNorm(1, cout)
        self.act = nn.GELU()

    def forward(self, x):  # x: [B,C,T]
        x = F.pad(x, (2 * self.dilation, 0))
        return self.act(self.norm(self.conv(x)))


class GeoTCN(nn.Module):
    """Causal TCN over per-frame geometric features."""

    def __init__(self, cin=3, hidden=64):
        super().__init__()
        self.inp = nn.Linear(cin, hidden)
        self.blocks = nn.ModuleList(
            [CausalConvBlock(hidden, hidden, d) for d in (1, 2, 4)]
        )
        self.out_norm = nn.LayerNorm(hidden)

    def forward(self, x):  # x: [B,T,C]
        h = self.inp(x).transpose(1, 2)  # [B,H,T]
        for b in self.blocks:
            h = h + b(h)
        return self.out_norm(h.transpose(1, 2))  # [B,T,H]


class TemporalTCN(nn.Module):
    """Causal TCN at 128-d over appearance embeddings (baseline B4)."""

    def __init__(self, d=128, hidden=128):
        super().__init__()
        self.blocks = nn.ModuleList(
            [CausalConvBlock(d, hidden, dl) for dl in (1, 2, 4, 8)]
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x):  # [B,T,d]
        h = x.transpose(1, 2)
        for b in self.blocks:
            h = h + b(h)
        return self.norm(h.transpose(1, 2))


class CausalAttention(nn.Module):
    def __init__(self, d=128, nhead=4, layers=2, causal=True, maxlen=64):
        super().__init__()
        self.d = d
        self.causal = causal
        self.pos = nn.Parameter(torch.zeros(1, maxlen, d))
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=nhead, dim_feedforward=2 * d, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(maxlen, maxlen, dtype=torch.bool), diagonal=1),
        )

    def forward(self, x):  # [B,T,d]
        T = x.shape[1]
        x = x + self.pos[:, :T]
        if self.causal:
            m = self.mask[:T, :T]
            out = self.encoder(x, mask=m)
        else:
            out = self.encoder(x)
        return out


class AttentionPool(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.proj = nn.Linear(d, d)

    def forward(self, x):  # [B,T,d]
        q = self.query.expand(x.shape[0], 1, x.shape[2])
        scores = torch.bmm(q, x.transpose(1, 2)) / math.sqrt(x.shape[2])  # [B,1,T]
        w = torch.softmax(scores, dim=-1)
        return torch.bmm(w, x).squeeze(1)  # [B,d]


class Head(nn.Module):
    def __init__(self, din, dout, hidden=128, p=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(din, hidden), nn.GELU(), nn.Dropout(p), nn.Linear(hidden, dout)
        )

    def forward(self, x):
        return self.net(x)


class GTFNet(nn.Module):
    """Gated Two-Stream Fusion Network.

    model_name in:
      gtfnet        full: appearance + geometry, gated fusion, causal attention
      gtfnet_concat  fusion=concat
      gtfnet_sum     fusion=sum
      gtfnet_bi      bidirectional attention (non-causal)
      app_attn       appearance only + causal attention (B6)
      geo_tcn        geometry only (B5)
      frame_cnn      center-frame ResNet-18 (B1)
      mean_pool       ResNet-18 + temporal mean pool (B2)
      cnn_lstm       ResNet-18 + LSTM (B3)
      cnn_tcn        ResNet-18 + TCN (B4)
    """

    NAMES = ("gtfnet", "gtfnet_concat", "gtfnet_sum", "gtfnet_bi", "app_attn",
             "geo_tcn", "frame_cnn", "mean_pool", "cnn_lstm", "cnn_tcn")

    def __init__(self, model_name="gtfnet", num_classes=3, pretrained=True,
                 T=30, d=128, geo_dims=3, geo_slice="full"):
        super().__init__()
        assert model_name in self.NAMES
        self.name = model_name
        self.d = d
        self.geo_slice = {"full": (0, 1, 2), "ear": (0,), "earmar": (0, 1)}[geo_slice]
        geo_dims = len(self.geo_slice)
        self.use_app = model_name in (
            "gtfnet", "gtfnet_concat", "gtfnet_sum", "gtfnet_bi", "app_attn",
            "frame_cnn", "mean_pool", "cnn_lstm", "cnn_tcn")
        self.use_geo = model_name in ("gtfnet", "gtfnet_concat", "gtfnet_sum",
                                      "gtfnet_bi", "geo_tcn")
        if self.use_app:
            self.encoder = make_encoder(pretrained)
            self.app_proj = nn.Linear(512, d)
        if self.use_geo:
            self.geo_tcn = GeoTCN(cin=geo_dims, hidden=64)
            self.geo_proj = nn.Linear(64, d)
        fusion = "gate"
        if model_name == "gtfnet_concat":
            fusion = "concat"
        elif model_name == "gtfnet_sum":
            fusion = "sum"
        self.fusion = fusion
        if fusion == "gate":
            self.gate_fc = nn.Linear(2 * d, d)
        elif fusion == "concat":
            self.fuse_proj = nn.Linear(2 * d, d)
        temporal = "attn"
        if model_name == "cnn_lstm":
            temporal = "lstm"
        elif model_name in ("cnn_tcn", "geo_tcn"):
            temporal = "tcn"
        elif model_name in ("mean_pool", "frame_cnn"):
            temporal = "none"
        self.temporal = temporal
        if temporal == "attn":
            self.attn = CausalAttention(d=d, causal=(model_name != "gtfnet_bi"),
                                        maxlen=max(64, T))
        elif temporal == "lstm":
            self.lstm = nn.LSTM(d, d, num_layers=2, batch_first=True)
        elif temporal == "tcn":
            self.tcn = TemporalTCN(d=d, hidden=d)
        self.pool = AttentionPool(d) if temporal in ("attn", "tcn") else None
        self.head = Head(d, num_classes)
        self.T = T

    def forward(self, frames, geo):
        """frames: [B,T,3,H,W]; geo: [B,T,C]. Returns logits [B,num_classes]."""
        B, T = frames.shape[:2]
        a = None
        if self.use_app:
            flat = frames.reshape(B * T, *frames.shape[2:])
            a = self.encoder(flat).reshape(B, T, 512)
            a = self.app_proj(a)  # [B,T,d]
        m = None
        if self.use_geo:
            geo = geo[..., list(self.geo_slice)]
            m = self.geo_proj(self.geo_tcn(geo))  # [B,T,d]

        if self.name == "frame_cnn":
            return self.head(a[:, T // 2])
        if self.name == "mean_pool":
            return self.head(a.mean(dim=1))
        if self.name == "geo_tcn":
            m = self.tcn(m) if self.temporal == "tcn" else m
            return self.head(self.pool(m))

        if a is not None and m is not None:
            if self.fusion == "gate":
                z = torch.sigmoid(self.gate_fc(torch.cat([a, m], dim=-1)))
                h = z * a + (1 - z) * m
            elif self.fusion == "concat":
                h = self.fuse_proj(torch.cat([a, m], dim=-1))
            else:
                h = a + m
        else:
            h = a if a is not None else m

        if self.temporal == "lstm":
            out, _ = self.lstm(h)
            return self.head(out[:, -1])
        if self.temporal == "tcn":
            h = self.tcn(h)
            return self.head(h[:, -1])
        h = self.attn(h)
        return self.head(self.pool(h))

    def gate_values(self, frames, geo):
        """Return per-timestep gate z for analysis (gtfnet only)."""
        assert self.fusion == "gate"
        B, T = frames.shape[:2]
        a = self.app_proj(self.encoder(frames.reshape(B * T, *frames.shape[2:])).reshape(B, T, 512))
        m = self.geo_proj(self.geo_tcn(geo))
        return torch.sigmoid(self.gate_fc(torch.cat([a, m], dim=-1)))


def count_flops(model, T=30, img=128, geo=3, num_classes=3):
    """MACs counter via forward hooks (Conv2d/Conv1d/Linear)."""
    counts = {"macs": 0.0, "params": 0.0}
    hooks = []

    def conv_hook(module, inp, out):
        k = module.kernel_size
        if isinstance(k, tuple):
            kh, kw = (k * 2)[:2] if len(k) == 1 else (k[0], k[1])
        else:
            kh = kw = k
        cin = module.in_channels // module.groups
        cout = out.shape[1] * module.groups
        oh = out.shape[-2] if module.bias is not None or True else 1
        ow = out.shape[-1]
        spatial = oh * ow
        counts["macs"] += float(cin * cout * kh * kw * spatial)

    def lin_hook(module, inp, out):
        fin = module.in_features
        fout = module.out_features
        counts["macs"] += float(fin * fout) * float(np.prod(out.shape[:-1]) or 1)

    for mod in model.modules():
        if isinstance(mod, (nn.Conv2d, nn.Conv1d)):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
    counts["params"] = float(sum(p.numel() for p in model.parameters()))
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        f = torch.zeros(1, T, 3, img, img, device=device)
        g = torch.zeros(1, T, geo, device=device)
        model(f, g)
    for h in hooks:
        h.remove()
    return counts
