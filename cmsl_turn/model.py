"""The EA-VQ-SeqAE v004b encoder, event pooling, quantizer and decoder."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class EAVQSeqAEConfig:
    codebook_size: int
    seed: int = 0
    model_name: str = "ea_vq_seqae"
    version: str = "v004b_selectedK_oof"
    input_dim: int | None = None
    latent_dim: int = 32
    hidden_dim: int = 128
    decoder_regime_dim: int = 32
    pooling: str = "mean"
    epochs: int = 80
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    derivative_weight: float = 0.10
    acceleration_weight: float = 0.01
    vq_weight: float = 0.05
    commitment_weight: float = 0.0125
    balance_weight: float = 0.005
    vq_temperature: float = 1.0
    num_workers: int = 0
    device: str = "cpu"


class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size: int, latent_dim: int, temperature: float):
        super().__init__()
        self.codebook = nn.Embedding(codebook_size, latent_dim)
        self.temperature = temperature
        nn.init.uniform_(self.codebook.weight, -1.0 / codebook_size, 1.0 / codebook_size)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        distances = (
            z.pow(2).sum(dim=1, keepdim=True)
            - 2 * z @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(dim=1).unsqueeze(0)
        )
        indices = torch.argmin(distances, dim=1)
        quantized = self.codebook(indices)
        quantized_st = z + (quantized - z).detach()
        soft_probs = torch.softmax(-distances / self.temperature, dim=1)
        return {
            "quantized": quantized,
            "quantized_st": quantized_st,
            "indices": indices,
            "soft_probs": soft_probs,
            "confidence": soft_probs.max(dim=1).values,
            "distances": distances,
        }


def time_features(batch: int, t_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    time = torch.linspace(0, 1, t_len, device=device, dtype=dtype)
    features = torch.stack([torch.sin(2 * np.pi * time), torch.cos(2 * np.pi * time)], dim=1)
    return features.unsqueeze(0).repeat(batch, 1, 1)


def event_pool(
    z_seq: torch.Tensor, toeoff_idx: torch.Tensor, pooling: str
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, t_len, _ = z_seq.shape
    toe = toeoff_idx.clamp(1, t_len - 2)
    pre_rows = []
    post_rows = []
    for i in range(batch):
        split = int(toe[i].item())
        pre = z_seq[i, : split + 1]
        post = z_seq[i, split:]
        if pooling == "final":
            pre_rows.append(pre[-1])
            post_rows.append(post[-1])
        else:
            pre_rows.append(pre.mean(dim=0))
            post_rows.append(post.mean(dim=0))
    return torch.stack(pre_rows, dim=0), torch.stack(post_rows, dim=0)


class EAVQSeqAEModel(nn.Module):
    def __init__(self, config: EAVQSeqAEConfig, t_len: int, n_channels: int):
        super().__init__()
        self.config = config
        self.t_len = t_len
        self.n_channels = n_channels
        self.input_proj = nn.Linear(n_channels + 2, config.hidden_dim)
        self.encoder = nn.GRU(
            config.hidden_dim,
            config.hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.to_latent = nn.Sequential(
            nn.LayerNorm(config.hidden_dim * 2),
            nn.Linear(config.hidden_dim * 2, config.latent_dim),
        )
        regime_dim = config.latent_dim * 3
        self.regime_norm = nn.LayerNorm(regime_dim)
        self.vq = VectorQuantizer(config.codebook_size, regime_dim, config.vq_temperature)
        self.regime_to_decoder = nn.Sequential(
            nn.Linear(regime_dim, config.decoder_regime_dim),
            nn.LayerNorm(config.decoder_regime_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(config.latent_dim + config.decoder_regime_dim + 2, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, n_channels),
        )
        self.register_buffer("loss_channel_scale", torch.ones(1, 1, n_channels))

    def forward(
        self, x: torch.Tensor, toeoff_idx: torch.Tensor, use_vq: bool = True
    ) -> dict[str, torch.Tensor]:
        time = time_features(x.shape[0], x.shape[1], x.device, x.dtype)
        enc_in = self.input_proj(torch.cat([x, time], dim=2))
        h, _ = self.encoder(enc_in)
        z_seq = self.to_latent(h)
        z_pre, z_post = event_pool(z_seq, toeoff_idx, self.config.pooling)
        z_delta = z_post - z_pre
        z_regime = self.regime_norm(torch.cat([z_pre, z_post, z_delta], dim=1))
        vq = self.vq(z_regime)
        z_condition = vq["quantized_st"] if use_vq else z_regime
        regime_emb = self.regime_to_decoder(z_condition).unsqueeze(1).repeat(1, x.shape[1], 1)
        recon = self.decoder(torch.cat([z_seq, regime_emb, time], dim=2))
        return {
            "recon": recon,
            "Z_seq": z_seq,
            "z_pre_summary": z_pre,
            "z_post_summary": z_post,
            "z_regime": z_regime,
            "z_quantized": vq["quantized"],
            "loss_channel_scale": self.loss_channel_scale,
            **vq,
        }
