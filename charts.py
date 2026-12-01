"""Подготавливает настройки Apache ECharts из результатов расчётов."""

# NumPy находит диапазон проекции и переводит координаты в обычные списки.
import numpy as np
from numpy.typing import NDArray

from analysis import ClusterProfile, RunEvaluation
from kmeans import KMeansStep

COLORS = ('#1d4ed8', '#b91c1c', '#047857', '#7e22ce', '#a16207', '#0e7490', '#be185d', '#4d7c0f')
SPECIES_COLORS = ('#b45309', '#7e22ce', '#0e7490')


# Фиксирует оси с равным масштабом и скрывает условную ось для одного признака.
def scatter_options(points: NDArray[np.float64], axis_names: tuple[str, str]) -> dict:
    lower, upper = points.min(axis=0), points.max(axis=0)
    midpoint = (lower + upper) / 2
    half_width = max(0.1, float((upper - lower).max()) * 0.56)
    axes = {
        axis: {
            'type': 'value', 'name': axis_names[index], 'show': bool(axis_names[index]),
            'nameLocation': 'middle', 'nameGap': 29 if index == 0 else 39,
            'min': round(float(midpoint[index]) - half_width, 3),
            'max': round(float(midpoint[index]) + half_width, 3),
        }
        for index, axis in enumerate(('xAxis', 'yAxis'))
    }
    return {
        **axes, 'grid': {'left': 62, 'right': 18, 'top': 18, 'bottom': 62},
        'animationDuration': 0, 'animationDurationUpdate': 400,
        'animationEasingUpdate': 'cubicOut',
        'tooltip': {'trigger': 'item', 'confine': True},
    }


# Формирует две постоянные серии: точки сохраняют координаты и ID, центры двигаются.
def scatter_series(points: NDArray[np.float64], observation_ids: tuple[int, ...],
                   step: KMeansStep, centers: NDArray[np.float64]) -> list[dict]:
    observations = []
    for index, (observation_id, coordinates) in enumerate(zip(observation_ids, points.tolist())):
        cluster = step.labels[index] if step.labels is not None else None
        caption = 'Группа ещё не назначена' if cluster is None else f'Кластер {cluster + 1}'
        observations.append({
            'id': f'penguin-{observation_id}', 'name': f'Пингвин № {observation_id}', 'value': coordinates,
            'itemStyle': {'color': '#64748b' if cluster is None else COLORS[cluster]},
            'tooltip': {'formatter': f'Пингвин № {observation_id}<br>{caption}'},
        })
    centroids = [
        {'id': f'center-{index}', 'name': f'Центроид {index + 1}', 'value': coordinates,
         'itemStyle': {'color': COLORS[index]}, 'tooltip': {'formatter': f'Центроид {index + 1}'}}
        for index, coordinates in enumerate(centers.tolist())
    ]
    return [
        {'id': 'observations', 'type': 'scatter', 'symbolSize': 8, 'universalTransition': True,
         'itemStyle': {'opacity': 0.8}, 'data': observations},
        {'id': 'centroids', 'type': 'scatter', 'symbol': 'diamond', 'symbolSize': 20, 'z': 5,
         'itemStyle': {'opacity': 1, 'borderWidth': 2, 'borderColor': '#fff'}, 'data': centroids},
    ]


# Задаёт неподвижные оси в исходных единицах для сравнения видов и кластеров.
def bill_comparison_options() -> dict:
    return {
        'animation': False,
        'grid': {'left': 65, 'right': 20, 'top': 15, 'bottom': 55},
        'tooltip': {'trigger': 'item', 'confine': True},
        'xAxis': {'type': 'value', 'name': 'Длина клюва, мм', 'scale': True,
                  'nameLocation': 'middle', 'nameGap': 32},
        'yAxis': {'type': 'value', 'name': 'Глубина клюва, мм', 'scale': True,
                  'nameLocation': 'middle', 'nameGap': 43},
    }


# Раскрашивает одни и те же измерения по выбранной группировке.
def bill_comparison_series(bill_sizes: NDArray[np.float64], observation_ids: tuple[int, ...],
                           labels: tuple[int, ...], species: tuple[str, ...],
                           palette: dict[str, str], by_species: bool) -> list[dict]:
    data = []
    for observation_id, (length, depth), cluster, species_name in zip(
        observation_ids, bill_sizes.tolist(), labels, species, strict=True,
    ):
        cluster_name = f'Кластер {cluster + 1}'
        group = species_name if by_species else cluster_name
        data.append({
            'id': f'penguin-{observation_id}', 'value': [length, depth],
            'itemStyle': {'color': palette[group]},
            'tooltip': {'formatter': f'Пингвин № {observation_id}<br>Вид: {species_name}<br>{cluster_name}'
                                     f'<br>Длина: {length:.1f} мм · глубина: {depth:.1f} мм'},
        })
    return [{'id': 'bill-measurements', 'type': 'scatter', 'data': data,
             'symbolSize': 8, 'itemStyle': {'opacity': 0.8}}]


# Строит WSS(k) или BSS(k) и выделяет выбранное k на неподвижной кривой.
def metric_options(results: dict[int, RunEvaluation | None], selected_k: int, metric: str) -> dict:
    data = []
    selected = []
    for k, result in results.items():
        value = None if result is None else result.wss if metric == 'WSS' else result.bss
        data.append({'name': f'k = {k}', 'value': [k, value], 'tooltip': {
            'formatter': f'k = {k}<br>{metric}: {value:.3f}' if value is not None else 'Нет результата',
        }})
        if k == selected_k and value is not None:
            selected.append([k, value])

    return {
        'animation': False, 'grid': {'left': 58, 'right': 28, 'top': 28, 'bottom': 30},
        'tooltip': {'trigger': 'item', 'confine': True},
        'xAxis': {'type': 'value', 'name': 'k', 'min': min(results), 'max': max(results), 'interval': 1},
        'yAxis': {'type': 'value', 'name': metric, 'min': 0},
        'series': [
            {'id': 'curve', 'name': metric, 'type': 'line', 'data': data,
             'symbolSize': 9, 'itemStyle': {'color': '#0369a1'}},
            {'id': 'selection', 'type': 'scatter', 'silent': True, 'z': 5,
             'data': selected, 'symbol': 'emptyCircle', 'symbolSize': 16,
             'itemStyle': {'color': '#b45309'}, 'tooltip': {'show': False}},
        ],
    }


# Группирует силуэты по кластерам и сортирует объекты внутри каждой группы.
def silhouette_options(result: RunEvaluation, observation_ids: tuple[int, ...]) -> dict:
    scores = result.silhouettes
    if scores is None:
        return {'xAxis': {}, 'yAxis': {}, 'series': [{'id': 'silhouettes', 'type': 'bar', 'data': []}]}

    order = sorted(range(len(scores)), key=lambda index: (result.run.labels[index], -scores[index]))
    names, data = [], []
    for index in order:
        cluster = result.run.labels[index]
        observation_id = observation_ids[index]
        names.append(f'№ {observation_id}')
        data.append({'value': scores[index], 'itemStyle': {'color': COLORS[cluster]}, 'tooltip': {
            'formatter': f'Пингвин № {observation_id} · кластер {cluster + 1}<br>Силуэт: {scores[index]:.3f}',
        }})

    return {
        'animation': False, 'grid': {'left': 22, 'right': 56, 'top': 24, 'bottom': 38},
        'tooltip': {'trigger': 'item', 'confine': True},
        'xAxis': {'type': 'value', 'min': -1, 'max': 1, 'name': 'Силуэт', 'nameLocation': 'middle', 'nameGap': 23},
        'yAxis': {'type': 'category', 'data': names, 'inverse': True, 'axisLabel': {'show': False},
                  'axisTick': {'show': False}},
        'dataZoom': [{'type': 'slider', 'yAxisIndex': 0, 'right': 5, 'showDetail': False}],
        'series': [{'id': 'silhouettes', 'type': 'bar', 'data': data, 'large': False, 'barCategoryGap': 0,
                    'markLine': {'silent': True, 'symbol': 'none', 'label': {'show': False},
                                 'lineStyle': {'color': '#334155', 'width': 2},
                                 'data': [{'xAxis': result.mean_silhouette}]}}],
    }


# Показывает средние измерения на общей шкале: ноль — среднее по всем птицам.
def profile_options(feature_names: tuple[str, ...], profiles: list[ClusterProfile]) -> dict:
    return {
        'animation': False, 'legend': {'type': 'scroll', 'bottom': 0},
        'grid': {'left': 48, 'right': 25, 'top': 24, 'bottom': 90},
        'tooltip': {'trigger': 'axis', 'confine': True},
        'xAxis': {'type': 'category', 'data': list(feature_names),
                  'axisLabel': {'width': 90, 'overflow': 'break', 'interval': 0}},
        'yAxis': {'type': 'value', 'name': 'Стандартные отклонения'},
        'series': [
            {'id': f'profile-{profile.cluster}', 'name': f'Кластер {profile.cluster + 1}',
             'type': 'line', 'symbolSize': 7, 'itemStyle': {'color': COLORS[profile.cluster]},
             'data': [round(value, 2) for value in profile.mean_standardized]}
            for profile in profiles
        ],
    }
