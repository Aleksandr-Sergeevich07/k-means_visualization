"""Веб-интерфейс демонстрации k-means."""

from functools import lru_cache

from nicegui import events, ui
from sklearn.datasets import make_blobs, make_moons

from charts import elbow_options, progress_options, scatter_options, scatter_series
from kmeans import Evaluation, KMeansStep, Points, evaluate_k

K_VALUES = range(1, 9)
RESTARTS = 12
DATASET_LABELS = {'blobs': 'Компактные группы', 'moons': 'Два полумесяца'}
DATASET_NOTES = {
    'blobs': 'Синтетический набор из трёх компактных групп. После k = 3 инерция снижается '
             'заметно медленнее, поэтому три кластера — обоснованный вариант для этих данных.',
    'moons': 'Синтетический набор из двух групп в форме полумесяцев. При k = 2 граница между '
             'кластерами — прямая, поэтому разбиение не воспроизводит структуру исходных групп.',
}
PHASE_TEXT = {
    'init': ('Инициализация', 'Начальные центроиды выбраны из исходных наблюдений. '
                              'На диаграмме наблюдения обозначены точками, центроиды — ромбами.'),
    'assign': ('Распределение наблюдений', 'Каждое наблюдение относится к кластеру ближайшего '
                                          'по евклидову расстоянию центроида. Цвет обозначает кластер.'),
    'update': ('Пересчёт центроидов', 'Для каждого непустого кластера новый центроид вычисляется '
                                      'как среднее по каждому признаку. Состав кластеров не меняется.'),
}


@lru_cache(maxsize=2)
def prepare_dataset(dataset: str) -> tuple[Points, dict[int, Evaluation]]:
    if dataset == 'blobs':
        points, _ = make_blobs(
            n_samples=150, centers=[(-3, -1), (0, 2.8), (3, -1)],
            cluster_std=0.65, random_state=42,
        )
    else:
        points, _ = make_moons(n_samples=150, noise=0.055, random_state=42)
    return points, evaluate_k(points, K_VALUES, restarts=RESTARTS)


def cluster_rows(step: KMeansStep) -> list[dict]:
    return [
        {
            'cluster': index + 1,
            'count': step.labels.count(index) if step.labels is not None else '—',
            'x': f'{x:.3f}', 'y': f'{y:.3f}',
        }
        for index, (x, y) in enumerate(step.centroids)
    ]


@ui.page('/')
def index() -> None:
    # Индекс шага и выбранный k принадлежат конкретной открытой странице.
    points, results = prepare_dataset('blobs')
    current_step = 0

    with ui.column().classes('w-full max-w-6xl mx-auto gap-5'):
        with ui.column().classes('gap-1'):
            ui.label('ИНТЕРАКТИВНАЯ ВИЗУАЛИЗАЦИЯ').classes('text-xs tracking-widest text-blue-700')
            ui.label('Кластеризация методом k-means').classes('text-3xl font-bold text-slate-900')
            ui.label('Пошаговое выполнение алгоритма Ллойда, оценка качества разбиения '
                     'и сравнение результатов при разных значениях k.').classes('text-slate-600')

        with ui.row().classes('w-full items-center gap-4'):
            dataset_select = ui.select(DATASET_LABELS, value='blobs', label='Набор данных').classes('w-56')
            k_select = ui.select(list(K_VALUES), value=3, label='Число кластеров k').classes('w-40')

        with ui.element('div').classes('w-full grid grid-cols-1 lg:grid-cols-2 gap-5 items-start'):
            with ui.card().classes('w-full min-w-0 gap-3'):
                ui.label('1. Построение кластеров').classes('text-xl font-semibold')
                scatter = ui.echart({}, renderer='svg').classes('w-full max-w-[32rem] mx-auto aspect-square')
                with ui.row().classes('items-center gap-2'):
                    reset_button = ui.button('В начало').props('flat no-caps')
                    back_button = ui.button('Назад').props('outline no-caps')
                    next_button = ui.button('Далее').props('unelevated no-caps')
                step_title = ui.label().classes('font-semibold text-blue-800')
                phase_note = ui.label().classes('text-sm text-slate-700 min-h-12')
                inertia_label = ui.label().classes('text-sm text-slate-700')
                ui.label('Изменение инерции по шагам').classes('font-semibold')
                progress = ui.echart({}, renderer='svg').classes('w-full h-44')

            with ui.column().classes('w-full min-w-0 gap-5'):
                with ui.card().classes('w-full gap-3'):
                    ui.label('2. Оценка разбиения').classes('text-xl font-semibold')
                    ui.label('Метод локтя').classes('font-semibold')
                    ui.label(
                        'Инерция — сумма квадратов расстояний от наблюдений до центроидов их кластеров. '
                        f'Для каждого k показана наименьшая итоговая инерция из {RESTARTS} запусков. '
                        'Нажатие на точку кривой открывает соответствующий запуск.'
                    ).classes('text-sm text-slate-700')
                    elbow = ui.echart({}, renderer='svg').classes('w-full h-64')
                    ui.label('Если после некоторого k снижение инерции заметно замедляется, '
                             'это значение можно рассматривать как подходящее число кластеров. '
                             'Выраженный перегиб есть не во всех наборах данных.').classes('text-sm text-slate-700')
                    silhouette_label = ui.label().classes('text-sm font-semibold')
                    ui.label('Коэффициент силуэта принимает значения от −1 до 1 и учитывает близость '
                             'наблюдений внутри кластеров и их отделённость от соседних кластеров. '
                             'Значения для разных k доступны в подсказках на графике.').classes('text-sm text-slate-600')

                with ui.card().classes('w-full gap-3'):
                    ui.label('3. Интерпретация результатов').classes('text-xl font-semibold')
                    dataset_note = ui.label(DATASET_NOTES['blobs']).classes('text-sm text-slate-700')
                    ui.label('Размеры кластеров и координаты центроидов на текущем шаге').classes('text-sm font-semibold')
                    table = ui.table(
                        columns=[
                            {'name': 'cluster', 'label': 'Кластер', 'field': 'cluster'},
                            {'name': 'count', 'label': 'Наблюдений', 'field': 'count'},
                            {'name': 'x', 'label': 'X', 'field': 'x'},
                            {'name': 'y', 'label': 'Y', 'field': 'y'},
                        ],
                        rows=[], row_key='cluster',
                    ).props('flat bordered dense hide-bottom').classes('w-full')

    def replace_options(chart: ui.echart, options: dict) -> None:
        chart.options.clear()
        chart.options.update(options)
        chart.update()

    def render_step() -> None:
        run = results[k_select.value].run
        step = run.steps[current_step]
        title, note = PHASE_TEXT[step.phase]
        if current_step == len(run.steps) - 1:
            note = ('Состав кластеров не изменился. Алгоритм достиг сходимости.' if run.converged
                    else 'Достигнуто максимальное число итераций. Показано последнее разбиение.')
        iteration = f' · итерация {step.iteration}' if step.iteration else ''
        step_title.set_text(f'{current_step + 1} / {len(run.steps)}{iteration} · {title}')
        phase_note.set_text(note)
        inertia_label.set_text('Инерция: —' if step.inertia is None else f'Инерция: {step.inertia:.3f}')

        scatter.options['series'] = scatter_series(points, step)
        scatter.update()
        progress.options['series'][1]['data'] = (
            [] if step.inertia is None else [[current_step + 1, step.inertia]]
        )
        progress.update()
        table.update_rows(cluster_rows(step))
        back_button.set_enabled(current_step > 0)
        reset_button.set_enabled(current_step > 0)
        next_button.set_enabled(current_step < len(run.steps) - 1)

    def move_to(index: int) -> None:
        nonlocal current_step
        last_step = len(results[k_select.value].run.steps) - 1
        current_step = min(max(index, 0), last_step)
        render_step()

    def select_k() -> None:
        result = results[k_select.value]
        elbow.options['series'][1]['data'] = [[result.k, result.inertia]]
        elbow.update()
        replace_options(progress, progress_options(result.run.steps))
        silhouette = result.silhouette
        silhouette_label.set_text(
            f'k = {result.k} · Коэффициент силуэта: '
            + ('не определён' if silhouette is None else f'{silhouette:.3f}')
        )
        move_to(0)

    def select_dataset(dataset: str) -> None:
        nonlocal points, results
        points, results = prepare_dataset(dataset)
        selected_k = k_select.value
        replace_options(scatter, scatter_options(points, results[selected_k].run.steps[0]))
        replace_options(elbow, elbow_options(results, selected_k))
        dataset_note.set_text(DATASET_NOTES[dataset])
        select_k()

    def choose_k_on_elbow(event: events.EChartPointClickEventArguments) -> None:
        if event.series_type == 'line':
            k_select.set_value(int(event.value[0]))

    reset_button.on_click(lambda: move_to(0))
    back_button.on_click(lambda: move_to(current_step - 1))
    next_button.on_click(lambda: move_to(current_step + 1))
    dataset_select.on_value_change(lambda event: select_dataset(event.value))
    k_select.on_value_change(select_k)
    elbow.on_point_click(choose_k_on_elbow)
    select_dataset(dataset_select.value)


if __name__ == '__main__':
    ui.run(title='Интерактивная визуализация k-means', language='ru', host='0.0.0.0', port=8080, reload=False, show=False)
