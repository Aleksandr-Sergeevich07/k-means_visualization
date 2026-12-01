"""Реализует алгоритм Ллойда и сохраняет историю без привязки к интерфейсу и данным."""

# dataclass описывает снимки и результат; Literal ограничивает допустимые фазы.
from dataclasses import dataclass
from typing import Literal

# NumPy считает расстояния и средние и создаёт воспроизводимый генератор чисел.
import numpy as np
from numpy.typing import ArrayLike, NDArray

Centroids = tuple[tuple[float, ...], ...]
Phase = Literal['init', 'assign', 'update']


@dataclass(frozen=True)
class KMeansStep:
    """Неизменяемый снимок одного кадра; в начальном кадре меток ещё нет."""

    iteration: int
    phase: Phase
    centroids: Centroids
    labels: tuple[int, ...] | None = None
    empty_clusters: tuple[int, ...] = ()


@dataclass(frozen=True)
class KMeansResult:
    """История запуска, итоговые метки и центры, признак сходимости."""

    steps: tuple[KMeansStep, ...]
    labels: tuple[int, ...]
    centroids: Centroids
    converged: bool


# Сохраняет копию состояния в кортежах, чтобы следующие итерации её не меняли.
def snapshot(iteration: int, phase: Phase, centroids: NDArray[np.float64],
             labels: NDArray[np.intp] | None = None,
             empty_clusters: tuple[int, ...] = ()) -> KMeansStep:
    saved_centroids = tuple(tuple(row) for row in centroids.tolist())
    saved_labels = tuple(labels.tolist()) if labels is not None else None
    return KMeansStep(iteration, phase, saved_centroids, saved_labels, empty_clusters)


# Находит для каждой строки ближайший центроид. Квадрат расстояния сохраняет порядок.
def assign_clusters(points: NDArray[np.float64], centroids: NDArray[np.float64]) -> NDArray[np.intp]:
    differences = points[:, None, :] - centroids[None, :, :]
    distances_squared = (differences ** 2).sum(axis=2)
    return distances_squared.argmin(axis=1)


@dataclass(frozen=True)
class KMeans:
    """Объединяет параметры одного запуска k-средних на числовой матрице."""

    k: int
    seed: int = 42
    max_iterations: int = 100

    # Выполняет назначение и пересчёт до неизменных меток или лимита пересчётов.
    def fit(self, points: ArrayLike) -> KMeansResult:
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] == 0 or not np.isfinite(points).all():
            raise ValueError('Нужна двумерная матрица конечных чисел хотя бы с одним признаком.')
        if not 1 <= self.k <= len(points) or self.max_iterations < 1:
            raise ValueError('Нужно 1 ≤ k ≤ число объектов и не менее одной итерации.')

        # choice выбирает k разных строк из списка уникальных наблюдений.
        unique_points = np.unique(points, axis=0)
        if self.k > len(unique_points):
            raise ValueError('Число кластеров превышает число различных наблюдений.')
        random = np.random.default_rng(self.seed)
        centroids = unique_points[random.choice(len(unique_points), self.k, replace=False)]
        steps = [snapshot(0, 'init', centroids)]

        labels = assign_clusters(points, centroids)
        steps.append(snapshot(1, 'assign', centroids, labels))
        converged = False

        for iteration in range(1, self.max_iterations + 1):
            empty_clusters = []
            for cluster in range(self.k):
                members = points[labels == cluster]
                if len(members):
                    centroids[cluster] = members.mean(axis=0)
                else:
                    # У пустой группы нет среднего: временно оставляем прежний центр.
                    empty_clusters.append(cluster)

            steps.append(snapshot(iteration, 'update', centroids, labels, tuple(empty_clusters)))
            new_labels = assign_clusters(points, centroids)
            steps.append(snapshot(iteration + 1, 'assign', centroids, new_labels))
            # array_equal проверяет, не сменил ли хотя бы один объект свой кластер.
            converged = bool(np.array_equal(new_labels, labels))
            labels = new_labels
            if converged:
                break

        return KMeansResult(tuple(steps), tuple(labels.tolist()), steps[-1].centroids, converged)
