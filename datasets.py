"""Загружает Palmer Penguins и подготавливает измерения для k-средних."""

# DictReader читает строки CSV по именам полей, Path находит локальный файл.
from csv import DictReader
from dataclasses import dataclass
from pathlib import Path

# NumPy формирует числовую матрицу, StandardScaler стандартизирует её столбцы.
import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler

MEASUREMENTS = {
    'bill_length_mm': ('Длина клюва', 'мм'),
    'bill_depth_mm': ('Глубина клюва', 'мм'),
    'flipper_length_mm': ('Длина ласты', 'мм'),
    'body_mass_g': ('Масса тела', 'г'),
}
SPECIES_NAMES = {'Adelie': 'Адели', 'Chinstrap': 'Антарктический', 'Gentoo': 'Папуанский'}
DATA_PATH = Path(__file__).resolve().parent / 'data' / 'penguins.csv'


@dataclass(frozen=True)
class Dataset:
    """Исходные и стандартизированные измерения в одном порядке с видами птиц."""

    features: tuple[tuple[str, str], ...]
    observation_ids: tuple[int, ...]
    measurements: NDArray[np.float64]
    standardized: NDArray[np.float64]
    species: tuple[str, ...]
    excluded_rows: int


def load_penguins(path: Path = DATA_PATH) -> Dataset:
    """Читает четыре измерения, пропускает неполные строки и стандартизирует признаки."""
    observations = []
    observation_ids = []
    species = []
    excluded_rows = 0

    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = DictReader(file) # Возвращает словарь пар зоголовок:значение для строк таблицы
        if not {*MEASUREMENTS, 'species'}.issubset(rows.fieldnames or ()):
            raise ValueError('В CSV отсутствуют обязательные столбцы Palmer Penguins.')

        for observation_id, row in enumerate(rows, start=1):
            values = [row[column] for column in MEASUREMENTS]
            if any(value in (None, '', 'NA') for value in values):
                excluded_rows += 1
                continue
            try:
                measurements = [float(value) for value in values]
                species_name = SPECIES_NAMES[row['species']]
            except (KeyError, ValueError) as error:
                raise ValueError(f'Некорректные данные наблюдения № {observation_id}.') from error
            if not np.isfinite(measurements).all() or min(measurements) <= 0:
                raise ValueError(f'Измерения наблюдения № {observation_id} должны быть конечными и положительными.')

            observations.append(measurements)
            observation_ids.append(observation_id)
            species.append(species_name)

    if not observations:
        raise ValueError('В файле нет наблюдений с полным набором измерений.')

    measurements = np.asarray(observations, dtype=float)
    # fit_transform вычитает среднее и делит на стандартное отклонение каждого признака.
    standardized = StandardScaler().fit_transform(measurements)
    return Dataset(tuple(MEASUREMENTS.values()), tuple(observation_ids), measurements,
                   standardized, tuple(species), excluded_rows)
