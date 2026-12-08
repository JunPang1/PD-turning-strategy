"""Single-model training and losses from the v004b study implementation."""

from dataclasses import replace
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .inference import expand_pelvis, validate_steps
from .model import EAVQSeqAEConfig, EAVQSeqAEModel


def normalize_by_train(X: np.ndarray, train_indices: np.ndarray) -> tuple[np.ndarray, dict]:
    train = X[train_indices]
    mean = train.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(train.std(axis=(0, 1), keepdims=True), 1e-6)
    return ((X - mean) / std).astype(np.float32), {"mean": mean, "std": std}


def stage_for_epoch(epoch: int, epochs: int) -> str:
    if epoch <= int(np.ceil(epochs * 0.5)):
        return "stage1_seqae_warmup"
    if epoch <= int(np.ceil(epochs * 0.75)):
        return "stage2_add_vq_softly"
    return "stage3_full_vq_finetune"


def stage_weights(config: EAVQSeqAEConfig, stage: str) -> dict[str, float]:
    if stage == "stage1_seqae_warmup":
        vq_w = commitment_w = balance_w = 0.0
    elif stage == "stage2_add_vq_softly":
        vq_w = config.vq_weight * 0.5
        commitment_w = config.commitment_weight * 0.5
        balance_w = config.balance_weight * 0.5
    else:
        vq_w = config.vq_weight
        commitment_w = config.commitment_weight
        balance_w = config.balance_weight
    return {
        "vq_loss_weight": vq_w,
        "commitment_loss_weight": commitment_w,
        "balance_loss_weight": balance_w,
    }


def compute_loss(x, out, config, weights) -> tuple[torch.Tensor, dict[str, float]]:
    recon = out["recon"]
    scale = out["loss_channel_scale"]
    recon_loss = torch.mean(((recon - x) * scale) ** 2)
    derivative_error = ((recon[:, 1:] - recon[:, :-1]) - (x[:, 1:] - x[:, :-1])) * scale
    derivative_loss = torch.mean(derivative_error**2)
    accel = recon[:, 2:] - 2 * recon[:, 1:-1] + recon[:, :-2]
    acceleration_loss = torch.mean(accel**2)
    vq_loss = torch.mean((out["quantized"] - out["z_regime"].detach()) ** 2)
    commitment_loss = torch.mean((out["z_regime"] - out["quantized"].detach()) ** 2)
    avg_probs = out["soft_probs"].mean(dim=0)
    uniform = torch.full_like(avg_probs, 1.0 / avg_probs.numel())
    balance_loss = torch.sum(avg_probs * torch.log((avg_probs + 1e-8) / uniform))
    total = (
        recon_loss
        + config.derivative_weight * derivative_loss
        + config.acceleration_weight * acceleration_loss
        + weights["vq_loss_weight"] * vq_loss
        + weights["commitment_loss_weight"] * commitment_loss
        + weights["balance_loss_weight"] * balance_loss
    )
    return total, {
        "total_loss": float(total.detach().cpu()),
        "reconstruction_loss": float(recon_loss.detach().cpu()),
        "rmse_neural": float(torch.sqrt(recon_loss).detach().cpu()),
        "derivative_loss": float(derivative_loss.detach().cpu()),
        "derivative_rmse_neural": float(torch.sqrt(derivative_loss).detach().cpu()),
        "acceleration_loss": float(acceleration_loss.detach().cpu()),
        "vq_loss": float(vq_loss.detach().cpu()),
        "commitment_loss": float(commitment_loss.detach().cpu()),
        "balance_loss": float(balance_loss.detach().cpu()),
    }


def make_loader(x_norm, toeoff_idx, indices, config, *, shuffle):
    dataset = TensorDataset(torch.from_numpy(x_norm[indices]), torch.from_numpy(toeoff_idx[indices]))
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=shuffle, num_workers=config.num_workers)


def run_epoch(model, loader, optimizer, config, stage: str, *, train: bool) -> dict[str, float]:
    device = torch.device(config.device)
    model.train(train)
    totals = {}
    n_samples = 0
    codes = []
    confidence = []
    weights = stage_weights(config, stage)
    with torch.set_grad_enabled(train):
        for x, toe in loader:
            x = x.to(device)
            out = model(x, toe.to(device), use_vq=stage != "stage1_seqae_warmup")
            loss, parts = compute_loss(x, out, config, weights)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            n_samples += len(x)
            codes.append(out["indices"].detach().cpu())
            confidence.append(out["confidence"].detach().cpu())
            for key, value in parts.items():
                totals[key] = totals.get(key, 0.0) + value * len(x)

    assignments = torch.cat(codes).numpy()
    counts = np.bincount(assignments, minlength=config.codebook_size)
    probs = counts[counts > 0] / n_samples
    return {
        **{key: value / n_samples for key, value in totals.items()},
        **weights,
        "active_code_count": len(probs),
        "code_usage_entropy": float(-np.sum(probs * np.log(probs))),
        "assignment_confidence_mean": float(torch.cat(confidence).numpy().mean()),
    }


def train_model(X, toeoff_idx, train_indices, val_indices, config: EAVQSeqAEConfig):
    """Fit one specified codebook from 17-channel steps and supplied split rows.

    Return the model at minimum validation RMSE, its normalization and the epoch log.
    """
    X, toeoff_idx = validate_steps(X, toeoff_idx)
    if not len(train_indices) or not len(val_indices):
        raise ValueError("Training and validation each require at least one step")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(False)

    x_norm, norm_stats = normalize_by_train(expand_pelvis(X), train_indices)
    config = replace(config, input_dim=x_norm.shape[2])
    model = EAVQSeqAEModel(config, *x_norm.shape[1:]).to(config.device)
    model.loss_channel_scale.copy_(torch.from_numpy(norm_stats["std"]).to(config.device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    train_loader = make_loader(x_norm, toeoff_idx, train_indices, config, shuffle=True)
    val_loader = make_loader(x_norm, toeoff_idx, val_indices, config, shuffle=False)

    history = []
    best_state = None
    best_val = np.inf
    for epoch in range(1, config.epochs + 1):
        stage = stage_for_epoch(epoch, config.epochs)
        train_metrics = run_epoch(model, train_loader, optimizer, config, stage, train=True)
        val_metrics = run_epoch(model, val_loader, None, config, stage, train=False)
        history.append({
            "epoch": epoch,
            "stage": stage,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        })
        if val_metrics["rmse_neural"] < best_val:
            best_val = val_metrics["rmse_neural"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.cpu(), norm_stats, history
