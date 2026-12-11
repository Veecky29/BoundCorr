"""Core BoundCorr layers: RevIN, the Single single-period folding backbone, and the low-rank fallback."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    """Instance normalization along the time axis (affine optional)."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
            self.beta = nn.Parameter(torch.zeros(1, 1, num_features))

    def forward(self, x: torch.Tensor, mode: str, stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        # x: [B, T, C]
        if mode == "norm":
            mean = x.mean(dim=1, keepdim=True)
            std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
            x = (x - mean) / std
            if self.affine:
                x = x * self.gamma + self.beta
            return x, (mean, std)
        if mode == "denorm":
            assert stats is not None
            mean, std = stats
            if self.affine:
                x = (x - self.beta) / (self.gamma + self.eps)
            return x * std + mean
        raise ValueError(f"Unknown RevIN mode: {mode}")


class SingleFoldExpert(nn.Module):
    """SparseTSF-style single-period folding with shared linear over phases."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        period_len: int = 24,
        model_type: str = "linear",
        d_model: int = 16,
        use_conv: bool = True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.period_len = period_len
        self.seg_num_x = seq_len // period_len
        self.seg_num_y = pred_len // period_len
        if self.seg_num_x < 1 or self.seg_num_y < 1:
            raise ValueError(
                f"period_len={period_len} incompatible with L={seq_len}, H={pred_len}"
            )
        self.use_conv = use_conv
        if use_conv:
            k = 1 + 2 * (period_len // 2)
            self.conv1d = nn.Conv1d(
                1, 1, kernel_size=k, stride=1, padding=period_len // 2, bias=False
            )
        else:
            self.conv1d = None

        assert model_type in ("linear", "mlp")
        self.model_type = model_type
        if model_type == "linear":
            self.map = nn.Linear(self.seg_num_x, self.seg_num_y, bias=False)
        else:
            self.map = nn.Sequential(
                nn.Linear(self.seg_num_x, d_model),
                nn.ReLU(),
                nn.Linear(d_model, self.seg_num_y),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, L] normalized -> [B, C, H]."""
        b, c, l = x.shape
        assert l == self.seq_len
        if self.conv1d is not None:
            x = self.conv1d(x.reshape(-1, 1, self.seq_len)).reshape(b, c, self.seq_len) + x

        usable = self.seg_num_x * self.period_len
        x = x[..., -usable:]
        x = x.reshape(b * c, self.seg_num_x, self.period_len).permute(0, 2, 1)
        y = self.map(x)  # (B*C, w, seg_y)
        y = y.permute(0, 2, 1).reshape(b, c, self.pred_len)
        return y


class FallbackExpert(nn.Module):
    """Period-free low-rank linear (or tiny MLP)."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        rank: int = 8,
        kind: str = "lowrank",
        mlp_width: int = 16,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.kind = kind
        if kind == "lowrank":
            r = min(rank, seq_len, pred_len)
            self.A = nn.Parameter(torch.empty(pred_len, r))
            self.B = nn.Parameter(torch.empty(r, seq_len))
            nn.init.xavier_uniform_(self.A)
            nn.init.xavier_uniform_(self.B)
            self.mlp = None
        elif kind == "mlp":
            self.A = self.B = None
            self.mlp = nn.Sequential(
                nn.Linear(seq_len, mlp_width),
                nn.ReLU(),
                nn.Linear(mlp_width, pred_len),
            )
        else:
            raise ValueError(kind)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, L] -> [B, C, H]."""
        b, c, l = x.shape
        x_ = x.reshape(b * c, l)
        if self.kind == "lowrank":
            y = F.linear(x_, self.B)
            y = F.linear(y, self.A)
        else:
            y = self.mlp(x_)
        return y.reshape(b, c, self.pred_len)
