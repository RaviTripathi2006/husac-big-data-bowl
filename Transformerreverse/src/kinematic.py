"""A small, game-trained alternative to the neural encoder for development comparisons."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from .features import kinematic_summary


def movement_features(route):
    """Mirror-invariant summaries of release, acceleration, and the rest of a valid window.

    All windows have at least 15 frames. The four intervals end at 0.5, 1, 1.5 s
    and the end of the window. A short last interval reuses the last valid frame.
    """
    features = list(kinematic_summary(route))
    # Heading changes near a standstill are noisy. Use acceleration in yards/s² instead.
    signals = np.column_stack((route[:, 4], route[:, 5], np.abs(route[:, 6])))
    for start, stop in ((0, 5), (5, 10), (10, 15), (15, None)):
        interval = signals[min(start, len(route) - 1):stop]
        features.extend(interval.mean(0))
        features.extend(interval.std(0))
    return np.asarray(features, dtype=np.float64)


@dataclass
class GameMetric:
    """Linear embedding. Only fitting uses game and player identifiers."""

    mean: np.ndarray
    scale: np.ndarray
    projection: np.ndarray

    @classmethod
    def fit(cls, features, train_meta):
        """Weight directions by how well they reproduce across distinct games.

        In standardized coordinates, B is the equal-player average of cross-products
        between two different game means. This excludes same-game pairs, even for
        prolific players. Solve B v = lambda T v with ridge-regularized total
        covariance T and discard directions with nonpositive repeatability.
        """
        x = np.asarray(features, dtype=np.float64)
        if len(x) != len(train_meta) or not train_meta.split.eq("train").all():
            raise ValueError("Provide aligned training rows only")
        if not train_meta.source.eq("game").all():
            raise ValueError("Expected game training data")
        mean, scale = x.mean(0), x.std(0).clip(min=1e-6)
        z = (x - mean) / scale
        total = z.T @ z / len(z) + 0.1 * np.eye(z.shape[1])
        between = np.zeros_like(total)
        players = 0
        for rows in train_meta.groupby("nfl_id").indices.values():
            games = train_meta.iloc[rows].groupby("game_id").indices
            n = len(games)
            if n < 2:
                continue
            g = np.stack([z[rows[idx]].mean(0) for idx in games.values()])
            s = g.sum(0)
            between += (np.outer(s, s) - g.T @ g) / (n * (n - 1))
            players += 1
        if players < 2:
            raise ValueError("Need at least two players with multiple training games")
        values, directions = eigh(between / players, total)
        keep = values > 1e-10
        if not keep.any():
            raise ValueError("No repeatable movement directions in training data")
        return cls(mean, scale, directions[:, keep] * np.sqrt(values[keep]))

    def transform(self, features):
        return ((features - self.mean) / self.scale) @ self.projection
