"""Batching pour données tabulaires avec Keras 3 (tous backends)."""
from __future__ import annotations

import math

import keras
import numpy as np


class TabularBatches(keras.utils.PyDataset):
    """
    Générateur de batches utilisable directement dans model.fit / evaluate / predict.

    Paramètres
    ----------
    X, y : DataFrame/Series ou arrays (y optionnel pour predict).
    batch_size : taille des batches.
    shuffle : mélange les exemples à chaque epoch (à activer pour le train seulement).
    balance : rééquilibrage des classes (cible binaire uniquement), refait à chaque epoch
        - None          : distribution réelle
        - "oversample"  : la classe rare est tirée avec remise jusqu'à atteindre pos_ratio
        - "undersample" : la classe majoritaire est sous-échantillonnée (différemment
                          à chaque epoch) jusqu'à atteindre pos_ratio
    pos_ratio : proportion visée de la classe rare dans l'epoch (0.5 = équilibré).
    sample_weight : poids par exemple (optionnel).
    """

    def __init__(self, X, y=None, batch_size=256, shuffle=False, balance=None,
                 pos_ratio=0.5, sample_weight=None, seed=42, **kwargs):
        super().__init__(**kwargs)
        if balance not in (None, "oversample", "undersample"):
            raise ValueError("balance doit valoir None, 'oversample' ou 'undersample'.")
        if balance is not None and y is None:
            raise ValueError("balance nécessite y.")
        if not 0 < pos_ratio < 1:
            raise ValueError("pos_ratio doit être strictement entre 0 et 1.")

        self.X = np.asarray(X, dtype="float32")
        self.y = None if y is None else np.asarray(y).astype("float32")
        self.sw = None if sample_weight is None else np.asarray(sample_weight, "float32")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.balance = balance
        self.pos_ratio = pos_ratio
        self.rng = np.random.default_rng(seed)

        if balance is not None:
            classes, counts = np.unique(self.y, return_counts=True)
            if len(classes) != 2:
                raise ValueError("balance ne gère que les cibles binaires.")
            self._minority = classes[np.argmin(counts)]
            self._min_idx = np.where(self.y == self._minority)[0]
            self._maj_idx = np.where(self.y != self._minority)[0]

        self.indices = self._build_indices()

    def _build_indices(self) -> np.ndarray:
        if self.balance is None:
            idx = np.arange(len(self.X))
        elif self.balance == "oversample":
            n_min = int(round(len(self._maj_idx) * self.pos_ratio / (1 - self.pos_ratio)))
            extra = self.rng.choice(self._min_idx, size=n_min, replace=True)
            idx = np.concatenate([self._maj_idx, extra])
        else:  # undersample
            n_maj = int(round(len(self._min_idx) * (1 - self.pos_ratio) / self.pos_ratio))
            n_maj = min(n_maj, len(self._maj_idx))
            kept = self.rng.choice(self._maj_idx, size=n_maj, replace=False)
            idx = np.concatenate([self._min_idx, kept])
        if self.shuffle or self.balance is not None:
            self.rng.shuffle(idx)
        return idx

    def __len__(self) -> int:
        return math.ceil(len(self.indices) / self.batch_size)

    def __getitem__(self, i):
        sl = self.indices[i * self.batch_size:(i + 1) * self.batch_size]
        if self.y is None:
            return self.X[sl]
        if self.sw is None:
            return self.X[sl], self.y[sl]
        return self.X[sl], self.y[sl], self.sw[sl]

    def on_epoch_end(self):
        if self.shuffle or self.balance is not None:
            self.indices = self._build_indices()


def compute_class_weights(y) -> dict:
    """Poids 'balanced' : n / (k * effectif_classe). À passer à model.fit(class_weight=...)."""
    classes, counts = np.unique(np.asarray(y), return_counts=True)
    n = counts.sum()
    return {int(c): float(n / (len(classes) * k)) for c, k in zip(classes, counts)}


def make_datasets(data, batch_size=256, balance=None, pos_ratio=0.5, seed=42) -> dict:
    """
    Construit les générateurs train / val / test à partir d'un PreparedData.
    Seul le train est mélangé et éventuellement rééquilibré : validation et test
    gardent la distribution réelle pour que les métriques restent honnêtes.
    """
    out = {"train": TabularBatches(data.X_train, data.y_train, batch_size,
                                   shuffle=True, balance=balance,
                                   pos_ratio=pos_ratio, seed=seed)}
    if data.X_val is not None:
        out["val"] = TabularBatches(data.X_val, data.y_val, batch_size)
    out["test"] = TabularBatches(data.X_test, data.y_test, batch_size)
    return out