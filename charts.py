"""Преобразует шаги алгоритма в данные для ECharts."""

from math import ceil

from kmeans import Evaluation, KMeansStep, Points

CLUSTER_COLORS = (
    '#2563eb', '#dc2626', '#15803d', '#9333ea',
    '#b45309', '#0e7490', '#be185d', '#4d7c0f',
)


def scatter_axes(points: Points) -> dict:
    """Одинаковый масштаб по X/Y и запас для крайних точек."""
    low, high = points.min(axis=0), points.max(axis=0)
    midpoint = (low + high) / 2
    half_span = max(float((high - low).max()) * 0.58, 0.5)
    return {
        axis: {
            'type': 'value', 'name': name,
            'min': round(float(middle) - half_span, 2),
            'max': round(float(middle) + half_span, 2),
        }
        for axis, name, middle in zip(('xAxis', 'yAxis'), ('x', 'y'), midpoint)
    }


def scatter_options(points: Points, step: KMeansStep) -> dict:
    return {
        **scatter_axes(points),
        'grid': {'left': 48, 'right': 48, 'top': 48, 'bottom': 48},
        'animationDuration': 0,
        'animationDurationUpdate': 450,
        'animationEasingUpdate': 'cubicOut',
        'tooltip': {'trigger': 'item', 'confine': True},
        'series': scatter_series(points, step),
    }


def scatter_series(points: Points, step: KMeansStep) -> list[dict]:
    point_data = []
    for index, (x, y) in enumerate(points):
        cluster = None if step.labels is None else step.labels[index]
        point_data.append({
            'id': f'point-{index}',
            'name': f'Наблюдение {index + 1}',
            'value': [round(float(x), 3), round(float(y), 3)],
            'itemStyle': {'color': '#94a3b8' if cluster is None else CLUSTER_COLORS[cluster]},
        })

    centroid_data = [
        {
            'id': f'center-{cluster}',
            'name': f'Центроид {cluster + 1}',
            'value': [round(x, 3), round(y, 3)],
            'itemStyle': {'color': CLUSTER_COLORS[cluster]},
        }
        for cluster, (x, y) in enumerate(step.centroids)
    ]
    return [
        {
            'id': 'points', 'name': 'Наблюдения', 'type': 'scatter',
            'symbolSize': 9, 'universalTransition': True, 'data': point_data,
        },
        {
            'id': 'centroids', 'name': 'Центроиды', 'type': 'scatter',
            'symbol': 'diamond', 'symbolSize': 22, 'z': 4,
            'itemStyle': {'borderColor': '#fff', 'borderWidth': 2, 'opacity': 1},
            'data': centroid_data,
        },
    ]


def metric_options(x_name: str, x_min: int, x_max: int, y_max: float) -> dict:
    return {
        'animation': False,
        'grid': {'left': 65, 'right': 55, 'top': 23, 'bottom': 37},
        'tooltip': {'trigger': 'item', 'confine': True},
        'xAxis': {
            'type': 'value', 'name': x_name, 'min': x_min, 'max': x_max, 'minInterval': 1,
        },
        'yAxis': {'type': 'value', 'min': 0, 'max': max(1, ceil(y_max * 1.08))},
    }


def metric_series(data: list, selected: list) -> list[dict]:
    return [
        {
            'id': 'curve', 'type': 'line', 'name': 'Инерция',
            'data': data, 'symbolSize': 10,
            'itemStyle': {'color': '#2563eb'},
        },
        {
            'id': 'selected', 'type': 'scatter', 'silent': True,
            'symbolSize': 17, 'z': 5, 'data': selected,
            'itemStyle': {'color': 'transparent', 'borderColor': '#c2410c', 'borderWidth': 2},
            'tooltip': {'show': False},
        },
    ]


def elbow_options(results: dict[int, Evaluation], selected_k: int) -> dict:
    data = []
    for k, result in results.items():
        silhouette = 'не определён' if result.silhouette is None else f'{result.silhouette:.3f}'
        data.append({
            'value': [k, round(result.inertia, 3)],
            'tooltip': {'formatter': f'k = {k}<br>Инерция: {result.inertia:.3f}'
                                     f'<br>Коэффициент силуэта: {silhouette}'},
        })
    options = metric_options('k', min(results), max(results), max(r.inertia for r in results.values()))
    options['series'] = metric_series(data, [[selected_k, results[selected_k].inertia]])
    return options


def progress_options(steps: tuple[KMeansStep, ...]) -> dict:
    data = [
        [index + 1, round(step.inertia, 3)]
        for index, step in enumerate(steps)
        if step.inertia is not None
    ]
    options = metric_options('Шаг', 1, len(steps), max(value for _, value in data))
    options['series'] = metric_series(data, [])
    return options
