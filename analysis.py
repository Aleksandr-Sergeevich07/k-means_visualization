"""Оценивает разбиения, готовит проекцию для экрана и профили пингвинов."""

# Counter подсчитывает число птиц каждого вида в кластере.
from collections import Counter
from dataclasses import dataclass

# NumPy вычисляет суммы квадратов и средние измерения.
import numpy as np
from numpy.typing import ArrayLike, NDArray
# PCA строит двумерную проекцию; silhouette_samples оценивает каждый объект,
# adjusted_rand_score сравнивает готовое разбиение с известными видами.
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples

from datasets import Dataset
from kmeans import KMeans, KMeansResult


@dataclass(frozen=True)
class RunEvaluation:
    """Связывает результат выбранного запуска с итоговыми метриками."""

    k: int
    run: KMeansResult
    wss: float
    bss: float
    silhouettes: tuple[float, ...] | None

    # Возвращает среднее по объектам, если индивидуальные силуэты рассчитаны.
    @property
    def mean_silhouette(self) -> float | None:
        if self.silhouettes is None:
            return None
        return sum(self.silhouettes) / len(self.silhouettes)


@dataclass(frozen=True)
class ClusterProfile:
    """Размер группы, средние измерения в двух шкалах и видовой состав."""

    cluster: int
    size: int
    mean_measurements: tuple[float, ...]
    mean_standardized: tuple[float, ...]
    species_counts: dict[str, int]


# Складывает квадраты расстояний от объектов до центров назначенных им групп.
def within_sum_of_squares(points: NDArray[np.float64], result: KMeansResult) -> float:
    centroids = np.asarray(result.centroids)
    differences = points - centroids[np.asarray(result.labels)]
    return float((differences ** 2).sum())


# Считает расстояния от центров групп до общего среднего, взвешивая по размеру группы.
def between_sum_of_squares(points: NDArray[np.float64], result: KMeansResult) -> float:
    centroids = np.asarray(result.centroids)
    sizes = np.bincount(result.labels, minlength=len(centroids))
    differences = centroids - points.mean(axis=0)
    return float(np.sum(sizes * (differences ** 2).sum(axis=1)))


# Для каждого k выбирает сошедшийся запуск с k непустыми группами и минимальной WSS.
def evaluate_cluster_counts(points: NDArray[np.float64], counts: range,
                            seeds: range = range(10)) -> dict[int, RunEvaluation | None]:
    evaluations = {}
    for k in counts:
        candidates = (KMeans(k, seed=seed).fit(points) for seed in seeds)
        valid_runs = (run for run in candidates if run.converged and len(set(run.labels)) == k)
        best_run = min(valid_runs, key=lambda run: within_sum_of_squares(points, run), default=None)
        if best_run is None:
            evaluations[k] = None
            continue

        # Для одной группы и для групп из одних одиночек силуэт не определён.
        silhouettes = tuple(silhouette_samples(points, best_run.labels).tolist()) if 2 <= k < len(points) else None
        evaluations[k] = RunEvaluation(k, best_run, within_sum_of_squares(points, best_run),
                                       between_sum_of_squares(points, best_run), silhouettes)
    return evaluations


@dataclass(frozen=True)
class DisplayProjection:
    """Координаты наблюдений и правило отображения центроидов на тех же осях."""

    coordinates: NDArray[np.float64]
    axis_names: tuple[str, str]
    explanation: str
    model: PCA | None = None

    # Проецирует центры; для одного признака вторая координата условно равна нулю.
    def transform(self, centers: ArrayLike) -> NDArray[np.float64]:
        points = np.asarray(centers, dtype=float)
        if self.model is not None:
            return self.model.transform(points)
        if points.shape[1] == 1:
            return np.column_stack((points[:, 0], np.zeros(len(points))))
        return points


# Выбирает оси для показа по размерности и при необходимости обучает МГК один раз.
def project_observations(points: NDArray[np.float64], feature_names: tuple[str, ...]) -> DisplayProjection:
    if len(feature_names) == 1:
        return DisplayProjection(
            np.column_stack((points[:, 0], np.zeros(len(points)))), (f'{feature_names[0]} (ст.)', ''),
            'По горизонтали — выбранный стандартизированный признак. Вертикальная координата условна.',
        )
    if len(feature_names) == 2:
        return DisplayProjection(
            points, (f'{feature_names[0]} (ст.)', f'{feature_names[1]} (ст.)'),
            'Оси — два выбранных стандартизированных признака. Расстояния считаются в этих же координатах.',
        )

    model = PCA(n_components=2, svd_solver='full')
    coordinates = model.fit_transform(points)
    first, second = model.explained_variance_ratio_
    return DisplayProjection(
        coordinates, (f'ГК 1 ({first:.1%})', f'ГК 2 ({second:.1%})'),
        f'На графике — две главные компоненты. Расстояния считаются по всем выбранным признакам ({len(feature_names)}).',
        model,
    )


# Сравнивает номера кластеров с видами без учёта порядка и названий кластеров.
def species_agreement(species: tuple[str, ...], result: KMeansResult) -> float:
    return float(adjusted_rand_score(species, result.labels))


# Считает средние измерения и состав видов по меткам итогового разбиения.
def describe_clusters(dataset: Dataset, result: KMeansResult) -> list[ClusterProfile]:
    labels = np.asarray(result.labels)
    species = np.asarray(dataset.species)
    profiles = []
    for cluster in sorted(set(result.labels)):
        members = labels == cluster
        profiles.append(ClusterProfile(
            cluster=cluster,
            size=int(members.sum()),
            mean_measurements=tuple(dataset.measurements[members].mean(axis=0).tolist()),
            mean_standardized=tuple(dataset.standardized[members].mean(axis=0).tolist()),
            species_counts=dict(Counter(species[members].tolist())),
        ))
    return profiles
