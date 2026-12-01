"""Запускает учебное веб-приложение и связывает расчёты с интерфейсом NiceGUI."""

# cache повторно использует результаты для неизменного набора данных.
from functools import cache

# NiceGUI предоставляет страницы, элементы управления и события кликов по графику.
from nicegui import events, ui

from analysis import RunEvaluation, describe_clusters, evaluate_cluster_counts, project_observations, species_agreement
from charts import (
    COLORS, SPECIES_COLORS, bill_comparison_options, bill_comparison_series,
    metric_options, profile_options, scatter_options, scatter_series, silhouette_options,
)
from datasets import MEASUREMENTS, SPECIES_NAMES, load_penguins

K_VALUES = range(1, 9)
SEEDS = range(10)
ALL_FEATURES = tuple(range(len(MEASUREMENTS)))
STEP_TEXT = {
    'init': ('Инициализация', 'Начальные центроиды выбраны из наблюдений. Пингвины не распределены.'),
    'assign': ('Назначение', 'Каждый пингвин отнесён к ближайшему центроиду по выбранным признакам. '),
    'update': ('Пересчёт', 'Центроиды перемещаются в средние координаты своих групп.'),
}
CARD = 'w-full min-w-0 gap-4 p-5'
NOTE = 'text-sm text-slate-600'


# Готовит и запоминает историю и метрики для каждого применённого набора признаков.
@cache
def prepare_demo(columns: tuple[int, ...] = ALL_FEATURES):
    dataset = load_penguins()
    points = dataset.standardized[:, columns]
    names = tuple(dataset.features[index][0] for index in columns)
    projection = project_observations(points, names)
    evaluations = evaluate_cluster_counts(points, K_VALUES, SEEDS)
    return dataset, projection, evaluations


# Обновляет уже созданный график: его контейнер остаётся на прежнем месте.
def update_chart(chart: ui.echart, options: dict) -> None:
    chart.options.clear()
    chart.options.update(options)
    chart.update()


# Добавляет заголовок раздела интерфейса.
def section_title(text: str) -> None:
    ui.label(text).classes('text-xl font-semibold text-slate-900')


# Создаёт страницу. У каждой открытой страницы свой выбранный k и номер кадра.
@ui.page('/')
def index() -> None:
    dataset, projection, evaluations = prepare_demo()
    applied_columns = ALL_FEATURES
    feature_names = tuple(name for name, _ in dataset.features)
    bill_columns = [tuple(MEASUREMENTS).index(name) for name in ('bill_length_mm', 'bill_depth_mm')]
    bill_sizes = dataset.measurements[:, bill_columns]
    available_counts = [k for k, result in evaluations.items() if result is not None]
    first_k = 3 if 3 in available_counts else available_counts[0]
    current_step = 0

    with ui.column().classes('w-full max-w-6xl mx-auto gap-6 px-2 py-5'):
        with ui.column().classes('gap-1'):
            ui.label('РАСЧЁТНО-ГРАФИЧЕСКАЯ РАБОТА').classes('text-xs tracking-widest text-sky-800')
            ui.label('Кластеризация пингвинов методом k-средних').classes('text-3xl font-bold text-slate-900')
            ui.label(f'Palmer Penguins · {len(dataset.observation_ids)} птицы · четыре измерения. '
                     'Выделяем группы по размерам тела и клюва, затем сравниваем их с известными видами.').classes(NOTE)
            ui.link('Источник данных: Palmer Penguins', 'https://allisonhorst.github.io/palmerpenguins/',
                    new_tab=True).classes('text-sm')
            ui.link('К сравнению кластеров с реальными видами ↓', '#species-comparison').classes('text-sm')
       

        with ui.card().classes(CARD):
            section_title('Признаки для разбиения')
            with ui.row().classes('items-center gap-x-4 gap-y-1'):
                feature_checks = [ui.checkbox(name, value=True) for name in feature_names]
            with ui.row().classes('items-center gap-3'):
                apply_features = ui.button('Применить признаки').props('unelevated no-caps')
            feature_status = ui.label().classes(NOTE)

        with ui.row().classes('w-full items-center gap-2'):
            previous_k = ui.button(icon='remove').props('outline round dense').tooltip('Предыдущее k')
            k_select = ui.select(available_counts, value=first_k, label='Число кластеров k').classes('w-44')
            next_k = ui.button(icon='add').props('outline round dense').tooltip('Следующее k')
            ui.label('Смена k показывает итог запуска. «В начало» открывает первый кадр.').classes(NOTE)

        with ui.element('div').classes('grid w-full grid-cols-1 items-start gap-5 lg:grid-cols-2'):
            with ui.card().classes(CARD):
                section_title('1. Построение кластеров')
                projection_note = ui.label(projection.explanation).classes(f'{NOTE} min-h-14')
                scatter = ui.echart(scatter_options(projection.coordinates, projection.axis_names),
                                    renderer='svg').classes('w-full max-w-[520px] mx-auto aspect-square')
                with ui.row().classes('items-center gap-2'):
                    restart = ui.button('В начало').props('flat no-caps')
                    back = ui.button('Назад').props('outline no-caps')
                    forward = ui.button('Далее').props('unelevated no-caps')
                phase_title = ui.label().classes('font-semibold text-sky-900')
                phase_note = ui.label().classes(f'{NOTE} min-h-14')

            with ui.card().classes(CARD):
                section_title('2. Оценка разбиения')
                ui.label('Внутрикластерная сумма квадратов').classes('font-medium')
                wss_chart = ui.echart({}).classes('w-full h-52')
                ui.label('Межкластерная сумма квадратов').classes('font-medium')
                bss_chart = ui.echart({}).classes('w-full h-48')
                #ui.label(f'Для каждого k сравниваем {len(SEEDS)} начальных наборов центроидов. '
                #         'Выбирается запуск, сошедшийся с наименьшей внутрикластерной суммой.'
                #         ).classes(NOTE)
                evaluation_gaps = ui.label().classes(NOTE)

        with ui.card().classes(CARD):
            section_title('Силуэты наблюдений')
            silhouette_note = ui.label().classes(NOTE)
            silhouette_chart = ui.echart({}).classes('w-full h-80')

        ui.link_target('species-comparison')
        with ui.card().classes(CARD):
            section_title('3. Интерпретация результата')
            ui.label('Сравнение кластеров с реальными видами').classes('text-lg font-medium')
            comparison_mode = ui.toggle({'clusters': 'По кластерам', 'species': 'По видам'}, value='clusters')
            ari_label = ui.label().classes('font-medium')
            comparison_caption = ui.label().classes(NOTE)
            comparison_legend = ui.row().classes('gap-x-4 gap-y-2')
            comparison_chart = ui.echart(bill_comparison_options(), renderer='svg').classes('w-full h-80')
            ui.label('Профили и видовой состав кластеров').classes('text-lg font-medium')
            ui.label('Профили описывают все измерения, включая не выбранные для расчёта. '
                     'На графике 0 — среднее по всем птицам; '
                     'таблица — средние в исходных единицах и число птиц каждого вида. '
                     'Виды используются только для интерпретации готовых кластеров.').classes(NOTE)
            profile_note = ui.label().classes(NOTE)
            profile_chart = ui.echart({}).classes('w-full h-80')
            profile_table = ui.table(columns=[
                {'name': 'cluster', 'label': 'Кластер', 'field': 'cluster', 'align': 'left'},
                {'name': 'size', 'label': 'Птиц', 'field': 'size'},
                *[{'name': f'feature_{index}', 'label': f'{name}, {unit}', 'field': f'feature_{index}'}
                  for index, (name, unit) in enumerate(dataset.features)],
                *[{'name': f'species_{index}', 'label': name, 'field': f'species_{index}'}
                  for index, name in enumerate(SPECIES_NAMES.values())],
            ], rows=[], row_key='cluster').props('flat bordered dense hide-bottom').classes('w-full')

    # Возвращает результат для k из списка, где доступны только успешные запуски.
    def selected_result() -> RunEvaluation:
        result = evaluations[k_select.value]
        assert result is not None
        return result

    # Показывает очередной кадр. Модель МГК не обучается заново при обновлении.
    def render_step(animate: bool = True) -> None:
        run = selected_result().run
        step = run.steps[current_step]
        title, note = STEP_TEXT[step.phase]
        iteration = step.iteration
        if current_step == len(run.steps) - 1:
            iteration -= 1  # Последнее назначение проверяет результат последнего пересчёта.
            title = 'Сходимость' if run.converged else 'Лимит итераций'
            note = ('Ни один пингвин не сменил кластер. Состав групп и их центры больше не меняются.'
                    if run.converged else 'Достигнут лимит пересчётов; сходимость не подтверждена.')
        if step.empty_clusters:
            empty = ', '.join(str(cluster + 1) for cluster in step.empty_clusters)
            note += f' В пустых группах ({empty}) центроиды пока не меняются.'

        iteration_label = f' · итерация {iteration}' if iteration else ''
        phase_title.set_text(f'Кадр {current_step + 1} / {len(run.steps)}{iteration_label} · {title}')
        phase_note.set_text(note)
        centers = projection.transform(step.centroids)
        scatter.options['animation'] = animate
        scatter.options['series'] = scatter_series(projection.coordinates, dataset.observation_ids, step, centers)
        scatter.update()
        back.set_enabled(current_step > 0)
        restart.set_enabled(current_step > 0)
        forward.set_enabled(current_step < len(run.steps) - 1)

    # Ограничивает номер кадра диапазоном истории текущего запуска.
    def move_to_step(index: int) -> None:
        nonlocal current_step
        current_step = min(max(index, 0), len(selected_result().run.steps) - 1)
        render_step()

    # Меняет раскраску и легенду сравнения для итогового разбиения выбранного k.
    def render_species_comparison() -> None:
        result = selected_result()
        by_species = comparison_mode.value == 'species'
        if by_species:
            palette = dict(zip(SPECIES_NAMES.values(), SPECIES_COLORS, strict=True))
            #comparison_caption.set_text('Цвет — известный биологический вид.')
        else:
            palette = {f'Кластер {cluster + 1}': COLORS[cluster] for cluster in range(result.k)}
            #comparison_caption.set_text(f'Цвет — кластер из итогового разбиения при k = {result.k}.')

        comparison_legend.clear()
        with comparison_legend:
            for group, color in palette.items():
                with ui.row().classes('items-center gap-2'):
                    ui.element('span').classes('inline-block h-3 w-3 rounded-full').style(f'background-color: {color}')
                    ui.label(group).classes(NOTE)

        comparison_chart.options['series'] = bill_comparison_series(
            bill_sizes, dataset.observation_ids, result.run.labels, dataset.species, palette, by_species,
        )
        comparison_chart.update()

    # Обновляет графики и таблицу, которые описывают итог, а не промежуточный кадр.
    def render_final_result() -> None:
        result = selected_result()
        render_species_comparison()
        ari_label.set_text(f'Совпадение с видами (ARI): {species_agreement(dataset.species, result.run):.3f}')
        gaps = [str(k) for k, evaluation in evaluations.items() if evaluation is None]
        evaluation_gaps.set_text(f'Нет подходящего запуска для k: {", ".join(gaps)}.' if gaps else '')
        evaluation_gaps.set_visibility(bool(gaps))
        update_chart(wss_chart, metric_options(evaluations, result.k, 'WSS'))
        update_chart(bss_chart, metric_options(evaluations, result.k, 'BSS'))
        mean_silhouette = result.mean_silhouette
        silhouette_chart.set_visibility(mean_silhouette is not None)
        if mean_silhouette is None:
            silhouette_note.set_text('Для одной группы коэффициент силуэта не определён.')
        else:
            silhouette_note.set_text(f'Средний силуэт: {mean_silhouette:.3f}. Вертикальная линия — среднее; '
                                     'отрицательные значения указывают, какие назначения стоит проверить.')
            update_chart(silhouette_chart, silhouette_options(result, dataset.observation_ids))

        profiles = describe_clusters(dataset, result.run)
        update_chart(profile_chart, profile_options(feature_names, profiles))
        rows = []
        for profile in profiles:
            rows.append({
                'cluster': f'Кластер {profile.cluster + 1}', 'size': profile.size,
                **{f'feature_{index}': f'{value:.1f}' for index, value in enumerate(profile.mean_measurements)},
                **{f'species_{index}': profile.species_counts.get(name, 0)
                   for index, name in enumerate(SPECIES_NAMES.values())},
            })
        profile_table.update_rows(rows)
        if len(profiles) > 1:
            # Сравниваем диапазон средних по кластерам на общей шкале.
            gaps = [max(values) - min(values) for values in zip(*(p.mean_standardized for p in profiles))]
            largest_gap = max(range(len(gaps)), key=gaps.__getitem__)
            profile_note.set_text(f'На стандартизированной шкале самый большой размах средних между группами '
                                  f'у признака «{feature_names[largest_gap]}»: {gaps[largest_gap]:.2f}.')
        else:
            profile_note.set_text('При k = 1 показан общий профиль всех птиц.')

    # При смене k сразу показывает итог нового запуска, без ложного движения центров.
    def select_k() -> None:
        nonlocal current_step
        chosen = available_counts.index(k_select.value)
        previous_k.set_enabled(chosen > 0)
        next_k.set_enabled(chosen < len(available_counts) - 1)
        current_step = len(selected_result().run.steps) - 1
        render_step(animate=False)
        render_final_result()

    # Показывает, какие признаки использованы в расчёте, и запрещает пустой выбор.
    def update_feature_controls() -> None:
        selected = tuple(index for index, checkbox in enumerate(feature_checks) if checkbox.value)
        apply_features.set_enabled(bool(selected) and selected != applied_columns)
        names = ', '.join(feature_names[index] for index in applied_columns)
        note = ' Выбери хотя бы один признак.' if not selected else ''
        if selected and selected != applied_columns:
            note = ' Нажми «Применить признаки», чтобы обновить расчёт.'
        feature_status.set_text(f'В расчёте: {names}.{note}')

    # Загружает расчёт для выбранных признаков и сохраняет k, если оно доступно.
    def apply_selected_features() -> None:
        nonlocal applied_columns, projection, evaluations, available_counts
        selected = tuple(index for index, checkbox in enumerate(feature_checks) if checkbox.value)
        if not selected or selected == applied_columns:
            return

        _, projection, evaluations = prepare_demo(selected)
        applied_columns = selected
        available_counts = [k for k, result in evaluations.items() if result is not None]
        projection_note.set_text(projection.explanation)
        scatter.options.update(scatter_options(projection.coordinates, projection.axis_names))
        current_k = k_select.value
        new_k = current_k if current_k in available_counts else available_counts[0]
        k_select.set_options(available_counts, value=new_k)
        if new_k == current_k:
            select_k()  # Если значение не изменилось, событие выбора k не сработает.
        update_feature_controls()

    # Отмечает признаки готового набора и сразу применяет их.
    def use_feature_preset(columns: tuple[int, ...]) -> None:
        for index, checkbox in enumerate(feature_checks):
            checkbox.set_value(index in columns)
        apply_selected_features()

    # Переходит к соседнему доступному k, не выходя за границы списка.
    def move_to_k(offset: int) -> None:
        chosen = available_counts.index(k_select.value) + offset
        if 0 <= chosen < len(available_counts):
            k_select.set_value(available_counts[chosen])

    # Клик по точке любой из двух кривых выбирает соответствующее k.
    def choose_k_on_chart(event: events.EChartPointClickEventArguments) -> None:
        if event.series_type == 'line' and event.value[0] in available_counts:
            k_select.set_value(int(event.value[0]))

    restart.on_click(lambda: move_to_step(0))
    back.on_click(lambda: move_to_step(current_step - 1))
    forward.on_click(lambda: move_to_step(current_step + 1))
    previous_k.on_click(lambda: move_to_k(-1))
    next_k.on_click(lambda: move_to_k(1))
    k_select.on_value_change(select_k)
    for checkbox in feature_checks:
        checkbox.on_value_change(update_feature_controls)
    apply_features.on_click(apply_selected_features)
    comparison_mode.on_value_change(render_species_comparison)
    wss_chart.on_point_click(choose_k_on_chart)
    bss_chart.on_point_click(choose_k_on_chart)
    previous_k.set_enabled(first_k != available_counts[0])
    next_k.set_enabled(first_k != available_counts[-1])
    render_step(animate=False)
    render_final_result()
    update_feature_controls()


if __name__ == '__main__':
    ui.run(title='Пошаговая кластеризация методом k-средних', language='ru', show=False, reload=False)
