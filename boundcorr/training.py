"""Training and evaluation loops for Single and BoundCorr.

The loop reproduces the original experiments:
  * Single: MSE loss, checkpoint with the lowest validation MSE, early stopping
    with patience on validation MSE.
  * BoundCorr: loss = MSE + mae_weight * MAE (mae_weight = 1.0 by default). Epoch 0
    (the frozen Single, alpha = 0) is recorded first. Unless the validation-MAE
    constraint is disabled, an epoch is eligible only if its validation MAE is at
    most the epoch-0 validation MAE + 1e-6; the eligible epoch with the lowest
    validation MSE is selected. Early stopping counts epochs that do not become
    the selected checkpoint.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from .data import get_loaders
from .models import BoundCorr, ModelConfig, build_model

DATASETS = ("etth1", "etth2", "ettm1", "ettm2", "electricity", "traffic", "exchange")
HORIZONS = (96, 192, 336, 720)
SEEDS = (2026, 2027, 2028)


def period_for(dataset: str) -> int:
    return 4 if dataset.lower().startswith("ettm") else 24


def batch_for(dataset: str) -> int:
    return 64 if dataset.lower().startswith("ett") else 32


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_tag(dataset: str, model: str, pred_len: int, seed: int) -> str:
    expert = "bounded_corr" if model == "boundcorr" else "single"
    return f"{dataset}_{expert}_uniform_h{pred_len}_s{seed}"


@torch.no_grad()
def evaluate(model, loader, device) -> Dict:
    model.eval()
    preds, trues = [], []
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        y = model(batch_x)
        preds.append(y.cpu().numpy())
        trues.append(batch_y.cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    true = np.concatenate(trues, axis=0)
    return {
        "mse": float(np.mean((pred - true) ** 2)),
        "mae": float(np.mean(np.abs(pred - true))),
        "n": int(pred.shape[0]),
    }


def train_run(
    dataset: str,
    model_name: str,
    pred_len: int,
    seed: int,
    data_root: str,
    out_dir: str,
    ckpt_dir: str,
    seq_len: int = 720,
    batch_size: Optional[int] = None,
    epochs: int = 30,
    patience: int = 10,
    lr: float = 1e-3,
    period_len: Optional[int] = None,
    features: str = "M",
    device: str = "",
    mae_weight: Optional[float] = None,
    init_single_ckpt: Optional[str] = None,
    fallback_rank: int = 8,
    disable_mae_constraint: bool = False,
    select_val_mae_ref: Optional[float] = None,
    overwrite: bool = False,
    verbose: bool = True,
) -> Dict:
    model_name = model_name.lower()
    if model_name not in ("single", "boundcorr"):
        raise ValueError(model_name)
    out_dir = Path(out_dir)
    ckpt_dir = Path(ckpt_dir)
    tag = run_tag(dataset, model_name, pred_len, seed)
    out_path = out_dir / f"{tag}.json"
    if out_path.exists() and not overwrite:
        if verbose:
            print(f"skip existing {out_path}")
        return json.loads(out_path.read_text())

    batch_size = batch_size or batch_for(dataset)
    period_len = period_len or period_for(dataset)
    if mae_weight is None:
        mae_weight = 1.0 if model_name == "boundcorr" else 0.0

    set_seed(seed)
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if verbose:
        print(f"device={dev} dataset={dataset} model={model_name} H={pred_len} seed={seed}")

    train_loader, val_loader, test_loader, n_features = get_loaders(
        dataset, data_root, seq_len=seq_len, pred_len=pred_len, batch_size=batch_size, features=features
    )
    cfg = ModelConfig(
        seq_len=seq_len,
        pred_len=pred_len,
        enc_in=n_features,
        period_len=period_len,
        fallback_rank=fallback_rank,
        model=model_name,
    )
    model = build_model(cfg)
    if model_name == "boundcorr":
        if not init_single_ckpt:
            raise SystemExit("BoundCorr requires a trained Single checkpoint (--single-ckpt)")
        model.load_frozen_single(init_single_ckpt)
        if verbose:
            print(f"loaded frozen Single from {init_single_ckpt}")
    model = model.to(dev)
    nparams = model.count_parameters()
    if verbose:
        print(f"enc_in={n_features} trainable_params={nparams}")

    optim = torch.optim.Adam(model.active_parameters(), lr=lr)
    criterion = nn.MSELoss()
    best_val = float("inf")
    best_state = None
    best_epoch = None
    patience_left = patience
    history = []

    is_bc = model_name == "boundcorr"
    auto_mae_ref = is_bc and select_val_mae_ref is None and not disable_mae_constraint
    constrained = select_val_mae_ref is not None or auto_mae_ref
    if constrained or is_bc:
        init_val = evaluate(model, val_loader, dev)
        if auto_mae_ref:
            select_val_mae_ref = float(init_val["mae"])
        if verbose:
            ref_txt = "none" if select_val_mae_ref is None else f"{select_val_mae_ref:.6f}"
            print(f"init val_mse={init_val['mse']:.6f} val_mae={init_val['mae']:.6f} mae_ref={ref_txt}")
        row = {"epoch": 0, "val_mse": init_val["mse"], "val_mae": init_val["mae"]}
        if is_bc:
            row["alpha"] = float(model.alpha().detach().cpu().item())
        history.append(row)
        init_eligible = (not constrained) or (init_val["mae"] <= select_val_mae_ref + 1e-6)
        if init_eligible:
            best_val = init_val["mse"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(dev)
            batch_y = batch_y.to(dev)
            optim.zero_grad()
            y = model(batch_x)
            loss = criterion(y, batch_y)
            if mae_weight:
                loss = loss + mae_weight * torch.mean(torch.abs(y - batch_y))
            loss.backward()
            optim.step()
            losses.append(loss.item())

        val = evaluate(model, val_loader, dev)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_mse": val["mse"],
            "val_mae": val["mae"],
            "sec": time.time() - t0,
        }
        if is_bc:
            row["alpha"] = float(model.alpha().detach().cpu().item())
        history.append(row)
        if verbose:
            extra = f" alpha={row['alpha']:.4f}" if is_bc else ""
            print(
                f"ep{epoch:03d} train={row['train_loss']:.6f} val_mse={row['val_mse']:.6f} "
                f"val_mae={row['val_mae']:.6f}{extra} ({row['sec']:.1f}s)"
            )
        eligible = True
        if constrained:
            eligible = val["mae"] <= select_val_mae_ref + 1e-6
        if eligible and val["mse"] < best_val - 1e-8:
            best_val = val["mse"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                if verbose:
                    print("early stop")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test = evaluate(model, test_loader, dev)
    result = {
        "dataset": dataset,
        "model": "BoundCorr" if is_bc else "Single",
        "seed": seed,
        "seq_len": seq_len,
        "pred_len": pred_len,
        "period_len": period_len,
        "batch_size": batch_size,
        "lr": lr,
        "epochs": epochs,
        "patience": patience,
        "params": nparams,
        "device": str(dev),
        "best_val_mse": best_val,
        "selected_epoch": best_epoch,
        "test_mse": test["mse"],
        "test_mae": test["mae"],
        "enc_in": n_features,
        "history": history,
    }
    if is_bc:
        result["test_alpha"] = float(model.alpha().detach().cpu().item())
        result["mae_weight"] = mae_weight
        result["fallback_rank"] = fallback_rank
        result["mae_constraint"] = bool(constrained)
        result["select_val_mae_ref"] = select_val_mae_ref
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": best_state,
            "cfg": cfg.to_dict(),
            "result": {k: v for k, v in result.items() if k != "history"},
        },
        ckpt_dir / f"{tag}.pt",
    )
    if verbose:
        print(f"TEST mse={test['mse']:.6f} mae={test['mae']:.6f}")
        print(f"wrote {out_path}")
    return result


def load_checkpoint_model(ckpt_path: str, device="cpu"):
    """Rebuild a Single or BoundCorr model from a checkpoint saved by train_run or the original runs."""
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = blob.get("cfg", {})
    sd = blob["model"]
    if sd is None:
        raise ValueError(f"{ckpt_path} has no stored weights")
    if "alpha_raw" in sd:
        model = BoundCorr(
            cfg.get("seq_len", 720),
            cfg["pred_len"],
            cfg["enc_in"],
            period_len=cfg.get("period_len", 24),
            use_conv=cfg.get("use_conv", True),
            fallback_rank=cfg.get("fallback_rank", 8),
        )
        model.load_state_dict(sd)
        model.freeze_period_expert()
        name = "boundcorr"
    else:
        period = cfg.get("w1", cfg.get("period_len", 24))
        model = SingleModel_from_cfg(cfg, period)
        own = model.state_dict()
        for k in own:
            if k in sd:
                own[k] = sd[k]
        model.load_state_dict(own)
        name = "single"
    return model.to(device).eval(), name, blob


def SingleModel_from_cfg(cfg, period):
    from .models import SingleModel

    return SingleModel(
        cfg.get("seq_len", 720),
        cfg["pred_len"],
        cfg["enc_in"],
        period_len=period,
        use_conv=cfg.get("use_conv", True),
        match_original_init=False,
    )
