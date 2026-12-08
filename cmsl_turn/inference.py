"""Load and apply the single-fold CMSL-Turn checkpoint on CPU."""

from pathlib import Path
import warnings

import numpy as np
import torch

from .model import EAVQSeqAEConfig, EAVQSeqAEModel


INPUT_SHAPE = (101, 17)
CHANNEL_SCHEMA = "CMSL_Turn_StLeg17_v1"
STATES = ("C1", "C2", "C3", "C4", "C5")
STEPPING_START = 10
PELVIS_SIGNS = np.array([1, -1, -1], dtype=np.float32)


def expand_pelvis(X: np.ndarray) -> np.ndarray:
    """Insert the stepping-side pelvic angles in the checkpoint's channel order."""
    stepping_pelvis = X[..., :len(PELVIS_SIGNS)] * PELVIS_SIGNS
    return np.concatenate((X[..., :STEPPING_START], stepping_pelvis, X[..., STEPPING_START:]), axis=-1)


def validate_steps(X: np.ndarray, toeoff_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1:] != INPUT_SHAPE or not len(X):
        raise ValueError(f"X must have nonempty shape (N, 101, 17), got {X.shape}")
    if X.dtype.kind not in "iuf":
        raise ValueError("X must contain real angles in degrees")
    with np.errstate(over="ignore"):
        X = X.astype(np.float32, copy=False)
    if not np.isfinite(X).all():
        raise ValueError("X must contain finite float32 angles")

    toe = np.asarray(toeoff_idx)
    if toe.shape != (len(X),) or toe.dtype.kind not in "iuf":
        raise ValueError("toeoff_idx must contain one integer per step")
    if not ((0 <= toe) & (toe < INPUT_SHAPE[0])).all() or not (toe == np.trunc(toe)).all():
        raise ValueError("toeoff_idx must contain 0-based integers in [0, 100]")
    return X, toe.astype(np.int64, copy=False)


class FrozenModel:
    """Assign steps to local codes and the corresponding locked consensus states."""

    def __init__(self, checkpoint: Path):
        # The reference PyTorch version warns about its internal checkpoint storage.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r"TypedStorage is deprecated\.", category=UserWarning, module=r"torch\._utils"
            )
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        metadata = payload["metadata"]
        self.config = EAVQSeqAEConfig(**metadata["config"])
        self.fold = metadata["fold"]
        if metadata["channel_schema"] != CHANNEL_SCHEMA or tuple(metadata["input_shape"]) != INPUT_SHAPE:
            raise ValueError("Checkpoint input schema differs from the CMSL-Turn 17-channel schema")
        n_model_channels = INPUT_SHAPE[1] + len(PELVIS_SIGNS)
        if self.config.input_dim != n_model_channels:
            raise ValueError("Checkpoint network configuration does not match the pelvic angle mapping")

        norm = metadata["normalization"]
        self.mean = np.asarray(norm["mean"], dtype=np.float32)
        self.std = np.asarray(norm["std"], dtype=np.float32)
        if (
            self.mean.shape != (n_model_channels,) or self.std.shape != self.mean.shape
            or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all()
            or np.any(self.std < 1e-6)
        ):
            raise ValueError("Checkpoint normalization must contain finite means and standard deviations for its channel layout")
        self.local_to_consensus = np.asarray(metadata["local_to_consensus"])
        if (
            self.local_to_consensus.shape != (self.config.codebook_size,)
            or not np.isin(self.local_to_consensus, STATES).all()
        ):
            raise ValueError("Checkpoint must map each local code to a C1–C5 state")

        with torch.random.fork_rng(devices=[]):
            self.model = EAVQSeqAEModel(self.config, INPUT_SHAPE[0], n_model_channels)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, X: np.ndarray, toeoff_idx: np.ndarray) -> dict[str, np.ndarray]:
        """Return state labels, reconstructed angles in public channel order and frozen-layout RMSE."""
        X, toeoff_idx = validate_steps(X, toeoff_idx)
        local = np.empty(len(X), dtype=np.int64)
        reconstruction = np.empty_like(X)
        rmse = np.empty(len(X), dtype=np.float32)
        model_stepping_start = STEPPING_START + len(PELVIS_SIGNS)
        for start in range(0, len(X), self.config.batch_size):
            batch = slice(start, start + self.config.batch_size)
            observed = expand_pelvis(X[batch])
            with np.errstate(over="ignore", invalid="ignore"):
                scaled = (observed - self.mean) / self.std
            if not np.isfinite(scaled).all():
                raise ValueError("Standardization produced nonfinite values")
            result = self.model(torch.from_numpy(scaled), torch.from_numpy(toeoff_idx[batch]))
            local[batch] = result["indices"].numpy()
            decoded = result["recon"].numpy() * self.std + self.mean
            rmse[batch] = np.sqrt(np.mean((decoded - observed) ** 2, axis=(1, 2)))
            reconstruction[batch, :, :STEPPING_START] = decoded[..., :STEPPING_START]
            reconstruction[batch, :, STEPPING_START:] = decoded[..., model_stepping_start:]
        if not np.isfinite(rmse).all():
            raise ValueError("Inference produced nonfinite reconstruction errors")
        return {
            "local_state": local,
            "consensus_state": self.local_to_consensus[local],
            "reconstruction": reconstruction,
            "recon_rmse_deg": rmse,
        }
