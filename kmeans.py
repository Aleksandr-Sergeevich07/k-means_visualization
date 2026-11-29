"""Алгоритм Ллойда и оценка разбиений. Не зависит от интерфейса."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import silhouette_score

Point = tuple[float, float]
Phase = Literal['init', 'assign', 'update']
Points = NDArray[np.float64]


@dataclass(frozen=True)
class KMeansStep:
    iteration: int
    phase: Phase
    centroids: tuple[Point, ...]
    labels: tuple[int, ...] | None = None
    inertia: float | None = None


@dataclass(frozen=True)
class KMeansRun:
    steps: tuple[KMeansStep, ...]
    converged: bool


@dataclass(frozen=True)
class Evaluation:
    k: int
    run: KMeansRun
    inertia: float
    silhouette: float | None


def squared_distances(points: Points, centroids: Points) -> Points:
    """Строка — точка, столбец — центроид."""
    differences = points[:, None, :] - centroids[None, :, :]
    return (differences ** 2).sum(axis=2)


def save_step(
    iteration: int,
    phase: Phase,
    points: Points,
    centroids: Points,
    labels: NDArray[np.intp] | None = None,
) -> KMeansStep:
    centers = tuple((float(x), float(y)) for x, y in centroids)
    if labels is None:
        return KMeansStep(iteration, phase, centers)
    inertia = float(((points - centroids[labels]) ** 2).sum())
    return KMeansStep(iteration, phase, centers, tuple(labels.tolist()), inertia)


def run_kmeans(
    points: Points, k: int, *, seed: int, max_iterations: int = 100
) -> KMeansRun:
    """Сохраняет отдельный снимок для назначения и для пересчёта."""
    if not 1 <= k <= len(points) or max_iterations < 1:
        raise ValueError('Нужно 1 ≤ k ≤ число точек и не менее одной итерации.')

    rng = np.random.default_rng(seed)
    initial_indices = rng.choice(len(points), size=k, replace=False)
    centroids = points[initial_indices]
    steps = [save_step(0, 'init', points, centroids)]
    previous_labels = None

    # После последнего пересчёта ещё раз назначаем точки ближайшим центрам.
    for iteration in range(1, max_iterations + 2):
        labels = squared_distances(points, centroids).argmin(axis=1)
        steps.append(save_step(iteration, 'assign', points, centroids, labels))

        if previous_labels is not None and np.array_equal(labels, previous_labels):
            return KMeansRun(tuple(steps), converged=True)
        if iteration > max_iterations:
            break

        new_centroids = centroids.copy()
        for cluster in range(k):
            members = points[labels == cluster]
            if len(members):
                new_centroids[cluster] = members.mean(axis=0)
            # В этой учебной реализации пустой кластер сохраняет прежний центр.
        centroids = new_centroids
        steps.append(save_step(iteration, 'update', points, centroids, labels))
        previous_labels = labels

    return KMeansRun(tuple(steps), converged=False)


def final_inertia(run: KMeansRun) -> float:
    inertia = run.steps[-1].inertia
    assert inertia is not None  # Последний шаг всегда содержит назначения.
    return inertia


def evaluate_k(points: Points, k_values: range, *, restarts: int) -> dict[int, Evaluation]:
    results = {}
    for k in k_values:
        runs = (run_kmeans(points, k, seed=seed) for seed in range(restarts))
        best_run = min(runs, key=final_inertia)
        labels = best_run.steps[-1].labels
        assert labels is not None
        # Силуэт определён только при 2 … n−1 непустых кластерах.
        silhouette = (
            float(silhouette_score(points, labels))
            if 2 <= len(set(labels)) < len(points)
            else None
        )
        results[k] = Evaluation(k, best_run, final_inertia(best_run), silhouette)
    return results
