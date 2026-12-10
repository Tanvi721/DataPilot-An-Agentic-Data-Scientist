"""PyTorch tabular MLP exposed as scikit-learn estimators, so it plugs into the same
Pipeline / cross-validation / permutation-importance flow as the classic models.

Imported lazily by app.automl; if torch is not installed the AutoML run simply skips it.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from torch import nn


def _make_network(n_in: int, n_out: int, hidden: tuple[int, ...], dropout: float) -> nn.Module:
    layers: list[nn.Module] = []
    previous = n_in
    for width in hidden:
        layers += [nn.Linear(previous, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout)]
        previous = width
    layers.append(nn.Linear(previous, n_out))
    return nn.Sequential(*layers)


class _TorchMLPBase(BaseEstimator):
    """Shared training loop (AdamW, early stopping on a validation split)."""

    def __init__(
        self,
        hidden=(128, 64),
        epochs=60,
        lr=1e-3,
        batch_size=128,
        weight_decay=1e-4,
        dropout=0.1,
        patience=8,
        random_state=42,
    ):
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.patience = patience
        self.random_state = random_state

    # subclasses define: _n_outputs(y), _prepare_targets(y), _loss(), _is_classifier
    def _train(self, X: np.ndarray, targets: np.ndarray, n_out: int, loss_fn: nn.Module) -> None:
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        order = rng.permutation(n)
        n_val = max(1, int(0.1 * n)) if n >= 20 else 0
        val_idx, train_idx = order[:n_val], order[n_val:]

        net = _make_network(X.shape[1], n_out, tuple(self.hidden), self.dropout)
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        x_all = torch.from_numpy(X)
        y_all = torch.from_numpy(targets)

        best_state, best_val, stale = None, float("inf"), 0
        for _ in range(self.epochs):
            net.train()
            perm = rng.permutation(train_idx)
            for start in range(0, len(perm), self.batch_size):
                batch = perm[start : start + self.batch_size]
                if len(batch) < 2:  # BatchNorm needs more than one sample
                    continue
                optimizer.zero_grad()
                loss = loss_fn(net(x_all[batch]), y_all[batch])
                loss.backward()
                optimizer.step()
            if n_val:
                net.eval()
                with torch.no_grad():
                    val_loss = float(loss_fn(net(x_all[val_idx]), y_all[val_idx]))
                if val_loss < best_val - 1e-5:
                    best_val, stale = val_loss, 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net_ = net
        self.n_features_in_ = X.shape[1]

    def _forward(self, X) -> torch.Tensor:
        X = np.asarray(X, dtype=np.float32)
        with torch.no_grad():
            return self.net_(torch.from_numpy(X))


class TorchMLPClassifier(ClassifierMixin, _TorchMLPBase):
    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        index = {c: i for i, c in enumerate(self.classes_)}
        targets = np.array([index[v] for v in y], dtype=np.int64)
        self._train(X, targets, len(self.classes_), nn.CrossEntropyLoss())
        return self

    def predict_proba(self, X):
        return torch.softmax(self._forward(X), dim=1).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class TorchMLPRegressor(RegressorMixin, _TorchMLPBase):
    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float32)
        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) or 1.0
        targets = ((y - self.y_mean_) / self.y_std_).reshape(-1, 1).astype(np.float32)
        self._train(X, targets, 1, nn.MSELoss())
        return self

    def predict(self, X):
        out = self._forward(X).numpy().reshape(-1)
        return out * self.y_std_ + self.y_mean_
