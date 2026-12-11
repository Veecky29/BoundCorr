"""BoundCorr models: the Single backbone and the bounded correction built on it."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from .layers import FallbackExpert, RevIN, SingleFoldExpert


@dataclass
class ModelConfig:
    seq_len: int = 720
    pred_len: int = 96
    enc_in: int = 7
    period_len: int = 24
    use_conv: bool = True
    fallback_rank: int = 8
    revin_affine: bool = False
    model: str = "single"  # single | boundcorr

    def to_dict(self) -> Dict:
        return asdict(self)


def _advance_rng_before_single(seq_len: int, pred_len: int, period_len: int, use_conv: bool) -> None:
    """Replay the random draws that preceded the Single weights in the original runs.

    The released Single checkpoints were produced by a container module that
    constructed two unused auxiliary experts (one before and one after the Single
    expert). Those constructions consumed random numbers, so the initial weights of
    Single, and the random state used afterwards by data shuffling, depend on them.
    Replaying the same draws keeps retraining consistent with the released results.
    The auxiliary modules are discarded immediately and are not part of the model.
    """
    w2 = 7
    n_hid = 2
    if use_conv:
        k = 1 + 2 * (period_len // 2)
        nn.Conv1d(1, 1, kernel_size=k, stride=1, padding=period_len // 2, bias=False)
    seg_num_x = seq_len // period_len
    seg_num_y = pred_len // period_len
    if seg_num_x >= w2 and seg_num_y >= 1:
        n_in = seg_num_x // w2
        p = torch.empty(n_hid, n_in)
        nn.init.xavier_uniform_(p)
        torch.randn(w2, w2)
        head = nn.Linear(n_hid * w2, seg_num_y, bias=False)
        nn.init.xavier_uniform_(head.weight)


def _advance_rng_after_single(seq_len: int, pred_len: int) -> None:
    a = torch.empty(pred_len, min(8, seq_len, pred_len))
    b = torch.empty(min(8, seq_len, pred_len), seq_len)
    nn.init.xavier_uniform_(a)
    nn.init.xavier_uniform_(b)


class SingleModel(nn.Module):
    """Single: SparseTSF-style channel-independent single-period linear backbone.

    Input x: [B, L, C] -> forecast y: [B, H, C]. RevIN is applied per window.
    The Single weights live under the ``single.`` prefix, matching released checkpoints.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        period_len: int = 24,
        use_conv: bool = True,
        revin_affine: bool = False,
        match_original_init: bool = True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.revin = RevIN(enc_in, affine=revin_affine)
        if match_original_init:
            _advance_rng_before_single(seq_len, pred_len, period_len, use_conv)
        self.single = SingleFoldExpert(seq_len, pred_len, period_len=period_len, use_conv=use_conv)
        if match_original_init:
            _advance_rng_after_single(seq_len, pred_len)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def active_parameters(self):
        return list(self.parameters())

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        x_n, stats = self.revin(x, "norm")
        xc = x_n.permute(0, 2, 1).contiguous()
        y = self.single(xc)
        y = y.permute(0, 2, 1).contiguous()
        y = self.revin(y, "denorm", stats)
        if return_aux:
            return y, {}
        return y


class BoundCorr(nn.Module):
    """BoundCorr: frozen Single plus a global scalar correction toward a low-rank fallback.

    y = y_Single + alpha * (y_fallback - y_Single),  alpha = tanh(alpha_raw),
    with alpha_raw initialized at 0. At initialization alpha = 0, so the forecast
    equals the frozen Single backbone.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        period_len: int = 24,
        use_conv: bool = True,
        fallback_rank: int = 8,
        revin_affine: bool = False,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.revin = RevIN(enc_in, affine=revin_affine)
        self.period_expert = SingleFoldExpert(
            seq_len, pred_len, period_len=period_len, use_conv=use_conv
        )
        self.local_expert = FallbackExpert(seq_len, pred_len, rank=fallback_rank, kind="lowrank")
        self.alpha_raw = nn.Parameter(torch.zeros(()))

    def alpha(self) -> torch.Tensor:
        return torch.tanh(self.alpha_raw)

    def freeze_period_expert(self) -> None:
        for p in self.period_expert.parameters():
            p.requires_grad = False
        self.period_expert.eval()

    def load_frozen_single(self, ckpt_path: str) -> None:
        """Load the Single weights from a trained Single checkpoint and freeze them."""
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        mapped = {}
        for k, v in sd.items():
            if k.startswith("single."):
                mapped["period_expert." + k[len("single."):]] = v
            elif k.startswith("period_expert."):
                mapped[k] = v
        missing = [
            "period_expert." + k
            for k in self.period_expert.state_dict()
            if "period_expert." + k not in mapped
        ]
        if missing:
            raise RuntimeError(
                f"Single checkpoint missing {missing}; have {[k for k in sd if k.startswith('single.')]}"
            )
        own = self.state_dict()
        own.update(mapped)
        self.load_state_dict(own)
        self.freeze_period_expert()

    def train(self, mode: bool = True):
        super().train(mode)
        # The frozen backbone stays in eval mode.
        if not any(p.requires_grad for p in self.period_expert.parameters()):
            self.period_expert.eval()
        return self

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def active_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        b, l, c = x.shape
        x_n, stats = self.revin(x, "norm")
        xc = x_n.permute(0, 2, 1).contiguous()
        y_s = self.period_expert(xc)
        y_f = self.local_expert(xc)
        alpha = self.alpha()
        y = y_s + alpha * (y_f - y_s)
        y = y.permute(0, 2, 1).contiguous()
        y = self.revin(y, "denorm", stats)
        if return_aux:
            return y, {"alpha": float(alpha.detach().item())}
        return y


def build_model(cfg: ModelConfig, match_original_init: bool = True) -> nn.Module:
    if cfg.model == "single":
        return SingleModel(
            cfg.seq_len,
            cfg.pred_len,
            cfg.enc_in,
            period_len=cfg.period_len,
            use_conv=cfg.use_conv,
            revin_affine=cfg.revin_affine,
            match_original_init=match_original_init,
        )
    if cfg.model == "boundcorr":
        return BoundCorr(
            cfg.seq_len,
            cfg.pred_len,
            cfg.enc_in,
            period_len=cfg.period_len,
            use_conv=cfg.use_conv,
            fallback_rank=cfg.fallback_rank,
            revin_affine=cfg.revin_affine,
        )
    raise ValueError(f"Unknown model: {cfg.model}")
