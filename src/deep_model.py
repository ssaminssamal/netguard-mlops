"""NetGuard MLOps 딥러닝 이상탐지 모델 (PyTorch Autoencoder).

정상 트래픽만으로 오토인코더를 학습한 뒤, 재구성 오차(reconstruction error)가
임계값을 넘는 샘플을 이상(공격)으로 판정하는 비지도(one-class) 접근이다.
학습 시 보지 못한 Zero-day 공격도 '정상 패턴에서 벗어났다'는 이유로 탐지할 수 있다.

sklearn 호환을 위해 `fit(X_normal)`, `predict_proba(X)`, `predict(X)`,
`score_samples(X)` 인터페이스를 제공한다.
"""

from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_HIDDEN_DIMS: tuple[int, ...] = (64, 32)
DEFAULT_LATENT_DIM = 16


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class Autoencoder(nn.Module):
    """대칭 MLP 오토인코더 (encoder: input -> hidden -> latent, decoder: 역순)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
        latent_dim: int = DEFAULT_LATENT_DIM,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        enc: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            enc.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        enc.extend([nn.Linear(prev, latent_dim), nn.ReLU()])
        self.encoder = nn.Sequential(*enc)

        dec: list[nn.Module] = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        dec.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderDetector:
    """정상 트래픽 전용 Autoencoder 이상탐지기 (sklearn 스타일 래퍼)."""

    def __init__(
        self,
        hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
        latent_dim: int = DEFAULT_LATENT_DIM,
        epochs: int = 25,
        batch_size: int = 512,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        dropout: float = 0.1,
        patience: int = 5,
        threshold_quantile: float = 0.99,
        val_fraction: float = 0.1,
        device: str = "auto",
        seed: int = 42,
        verbose: bool = False,
    ) -> None:
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.latent_dim = int(latent_dim)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.dropout = float(dropout)
        self.patience = int(patience)
        self.threshold_quantile = float(threshold_quantile)
        self.val_fraction = float(val_fraction)
        self.device = device
        self.seed = int(seed)
        self.verbose = bool(verbose)

        self.scaler_: StandardScaler | None = None
        self.model_: Autoencoder | None = None
        self.input_dim_: int | None = None
        self.threshold_: float | None = None
        self.score_scale_: float = 1.0
        self.history_: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        self.epochs_trained_: int = 0
        self.best_val_loss_: float | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, X_normal: Any, X_val_normal: Any | None = None) -> "AutoencoderDetector":
        X_arr = self._to_float32(X_normal)
        if X_arr.ndim != 2:
            raise ValueError("X_normal 은 2차원 배열이어야 합니다.")
        if len(X_arr) < 10:
            raise ValueError("Autoencoder 학습에는 최소 10개 이상의 정상 샘플이 필요합니다.")

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device = resolve_device(self.device)

        self.input_dim_ = X_arr.shape[1]
        self.scaler_ = StandardScaler().fit(X_arr)
        X_scaled = self.scaler_.transform(X_arr).astype(np.float32)

        if X_val_normal is None:
            rng = np.random.default_rng(self.seed)
            perm = rng.permutation(len(X_scaled))
            n_val = max(1, int(len(X_scaled) * self.val_fraction))
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
            X_tr, X_va = X_scaled[tr_idx], X_scaled[val_idx]
        else:
            X_tr = X_scaled
            X_va = self.scaler_.transform(self._to_float32(X_val_normal)).astype(np.float32)

        self.model_ = Autoencoder(
            input_dim=self.input_dim_,
            hidden_dims=self.hidden_dims,
            latent_dim=self.latent_dim,
            dropout=self.dropout,
        ).to(device)

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr)),
            batch_size=min(self.batch_size, len(X_tr)),
            shuffle=True,
            drop_last=len(X_tr) > self.batch_size,
        )
        val_tensor = torch.from_numpy(X_va).to(device)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        criterion = nn.MSELoss()

        best_state = copy.deepcopy(self.model_.state_dict())
        best_val = float("inf")
        bad_epochs = 0
        self.history_ = {"train_loss": [], "val_loss": []}

        for epoch in range(1, self.epochs + 1):
            self.model_.train()
            epoch_loss = 0.0
            n_batches = 0
            for (batch,) in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                recon = self.model_(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batches += 1
            train_loss = epoch_loss / max(n_batches, 1)

            self.model_.eval()
            with torch.no_grad():
                val_recon = self.model_(val_tensor)
                val_loss = float(criterion(val_recon, val_tensor).item())

            self.history_["train_loss"].append(train_loss)
            self.history_["val_loss"].append(val_loss)
            self.epochs_trained_ = epoch

            if self.verbose:
                print(f"[Autoencoder] epoch {epoch:03d} train={train_loss:.5f} val={val_loss:.5f}")

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = copy.deepcopy(self.model_.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    if self.verbose:
                        print(f"[Autoencoder] early stopping at epoch {epoch}")
                    break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        self.best_val_loss_ = best_val
        self.model_.to("cpu")  # 아티팩트는 CPU 상태로 보관

        # 정상 검증 샘플 재구성 오차 분포로 임계값·확률 스케일 결정
        val_scores = self.score_samples(X_va)
        self.threshold_ = float(np.quantile(val_scores, self.threshold_quantile))
        self.score_scale_ = float(max(np.std(val_scores), 1e-6))
        return self

    # -------------------------------------------------------------- scoring
    def _to_float32(self, X: Any) -> np.ndarray:
        if hasattr(X, "to_numpy"):
            X = X.to_numpy()
        return np.asarray(X, dtype=np.float32)

    def score_samples(self, X: Any) -> np.ndarray:
        """샘플별 재구성 MSE (클수록 이상)."""
        if self.model_ is None or self.scaler_ is None:
            raise RuntimeError("AutoencoderDetector 를 먼저 fit 해야 합니다.")
        X_scaled = self.scaler_.transform(self._to_float32(X)).astype(np.float32)
        device = next(self.model_.parameters()).device
        self.model_.eval()
        scores: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X_scaled), 2048):
                batch = torch.from_numpy(X_scaled[start : start + 2048]).to(device)
                recon = self.model_(batch)
                mse = torch.mean((recon - batch) ** 2, dim=1)
                scores.append(mse.cpu().numpy())
        return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)

    def predict_proba(self, X: Any) -> np.ndarray:
        """[P(정상), P(이상)] 형태의 2컬럼 배열.

        점수가 임계값과 같을 때 p=0.5가 되도록 정상 점수 표준편차를 온도로 하는
        시그모이드로 보정한다. `predict` 는 점수 >= 임계값 으로 직접 판정한다.
        """
        scores = self.score_samples(X)
        z = (scores - float(self.threshold_)) / max(float(self.score_scale_), 1e-6)
        p_anomaly = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        return np.column_stack([1.0 - p_anomaly, p_anomaly])

    def predict(self, X: Any) -> np.ndarray:
        scores = self.score_samples(X)
        return (scores >= float(self.threshold_)).astype(int)

    def set_threshold(self, threshold: float) -> "AutoencoderDetector":
        """운영 임계값 변경 (검증셋 F1 최대화 등)."""
        self.threshold_ = float(threshold)
        return self

    # ---------------------------------------------------------- persistence
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        model = state.get("model_")
        if model is not None:
            state["_model_state_dict"] = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            state["model_"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        model_state = state.pop("_model_state_dict", None)
        self.__dict__.update(state)
        if model_state is not None and self.input_dim_ is not None:
            model = Autoencoder(
                input_dim=self.input_dim_,
                hidden_dims=self.hidden_dims,
                latent_dim=self.latent_dim,
                dropout=self.dropout,
            )
            model.load_state_dict(model_state)
            model.eval()
            self.model_ = model
