"""
Модуль загрузки данных.
Скачивает открытый размеченный датасет по прямой ссылке,
выполняет аудит и нормализацию разметки, приводит данные к единой схеме.
Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

import csv
import os

import pandas as pd
import requests

from src.config import DATASET_PATH, DATASET_URLS, DATASET_NAME


# Словарь нормализации меток классов.
# В оригинальном файле RuReviews нейтральный класс подписан с опечаткой
# "neautral" вместо "neutral". Без этого сопоставления теряется весь
# нейтральный класс (30000 записей).
LABEL_ALIASES = {
    "negative": 0,
    "neg": 0,
    "neutral": 1,
    "neautral": 1,
    "neu": 1,
    "positive": 2,
    "pos": 2,
}

# Ожидаемое число записей в сбалансированной версии RuReviews.
# Используется как контроль корректности разбора файла.
EXPECTED_ROWS = 90000

# Допустимая доля дефектных записей. Если нераспознанных меток больше,
# это признак нарушенного разбора файла, а не шума в данных.
MAX_UNKNOWN_SHARE = 0.01


def download_dataset(force=False):
    """
    Скачивает датасет по прямой ссылке.
    Пробует несколько зеркал, чтобы загрузка не зависела от одного источника.
    """
    if os.path.exists(DATASET_PATH) and not force:
        print(f"Файл датасета уже существует: {DATASET_PATH}")
        return True

    for url in DATASET_URLS:
        try:
            print(f"Загрузка датасета: {url}")
            response = requests.get(url, timeout=180)
            response.raise_for_status()
            with open(DATASET_PATH, "wb") as f:
                f.write(response.content)
            size_mb = os.path.getsize(DATASET_PATH) / (1024 * 1024)
            print(f"Датасет сохранён: {DATASET_PATH} ({size_mb:.1f} МБ)")
            return True
        except Exception as exc:
            print(f"Не удалось загрузить по этой ссылке: {type(exc).__name__}: {exc}")

    print("Все ссылки недоступны. Проверьте интернет-соединение.")
    return False


def _detect_separator(path):
    """Определяет разделитель по первой строке файла."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline()

    candidates = ["\t", ";", ","]
    sep = max(candidates, key=lambda s: first_line.count(s))
    print(f"Определён разделитель: {repr(sep)}")
    return sep


def _read_raw_table(path):
    """
    Читает файл датасета.

    ВАЖНО: используется стандартный режим обработки кавычек QUOTE_MINIMAL.
    Часть отзывов содержит переносы строк внутри текста, и такие поля
    заключены в кавычки. Отключение обработки кавычек (QUOTE_NONE)
    приводит к разрыву одного отзыва на несколько строк и к появлению
    фрагментов текста в колонке меток.
    """
    sep = _detect_separator(path)

    df = pd.read_csv(
        path,
        sep=sep,
        encoding="utf-8",
        quoting=csv.QUOTE_MINIMAL,
        on_bad_lines="warn",
    )

    print(f"Колонки в файле: {list(df.columns)}")
    print(f"Прочитано строк: {len(df)}")

    if len(df) != EXPECTED_ROWS:
        print(
            f"ВНИМАНИЕ: ожидалось {EXPECTED_ROWS} записей, прочитано {len(df)}. "
            f"Возможна проблема с разбором файла."
        )
    else:
        print("Контроль числа записей пройден.")

    return df


def _normalize_columns(df):
    """Приводит названия колонок к схеме text / sentiment."""
    lower = {str(c).strip().lower(): c for c in df.columns}

    text_col = None
    for key in ("review", "text", "tweet", "sentence", "content"):
        if key in lower:
            text_col = lower[key]
            break

    label_col = None
    for key in ("sentiment", "label", "class", "polarity", "target"):
        if key in lower:
            label_col = lower[key]
            break

    if text_col is None or label_col is None:
        raise ValueError(
            f"Не удалось распознать колонки. Найдены: {list(df.columns)}"
        )

    out = df[[text_col, label_col]].copy()
    out.columns = ["text", "sentiment"]
    return out


def _audit_and_normalize_labels(df):
    """
    Аудит и нормализация разметки.
    Печатает исходные метки, выявляет нераспознанные значения,
    сопоставляет метки с целочисленными идентификаторами классов.
    """
    raw = df["sentiment"].astype(str).str.strip().str.lower()
    counts = raw.value_counts()

    print("Аудит разметки. Исходные метки и их количество:")
    for label, count in counts.items():
        status = "распознана" if label in LABEL_ALIASES else "НЕ РАСПОЗНАНА"
        shown = label if len(label) <= 50 else label[:50] + "..."
        print(f"  {shown:<55} {count:>7}  {status}")

    unknown_mask = ~raw.isin(list(LABEL_ALIASES))
    unknown_count = int(unknown_mask.sum())

    if unknown_count > 0:
        share = unknown_count / len(df)
        print(f"Нераспознанных записей: {unknown_count} ({share:.2%})")

        if share > MAX_UNKNOWN_SHARE:
            raise ValueError(
                "Более 1% записей имеют нераспознанные метки. "
                "Это признак нарушенного разбора файла, а не шума в разметке. "
                "Проверьте разделитель и режим обработки кавычек."
            )

        print("Единичные дефектные записи удалены.")
        df = df.loc[~unknown_mask].copy()
        raw = raw.loc[~unknown_mask]
    else:
        df = df.copy()
        print("Все метки распознаны.")

    df["sentiment"] = raw.map(LABEL_ALIASES).astype(int)
    return df


def _clean_rows(df):
    """Удаляет пустые и некорректные записи."""
    before = len(df)
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip().str.len() > 0]
    df = df.dropna(subset=["text", "sentiment"])
    df = df.reset_index(drop=True)
    print(f"Удалено пустых записей: {before - len(df)}")
    return df


def load_dataset():
    """
    Полный цикл: скачивание, чтение, аудит разметки, нормализация.
    Возвращает DataFrame с колонками text и sentiment.
    """
    print("=" * 70)
    print(f"ИСТОЧНИК ДАННЫХ: {DATASET_NAME}")
    print("=" * 70)

    if not download_dataset():
        raise FileNotFoundError("Датасет не загружен.")

    df = _read_raw_table(DATASET_PATH)
    df = _normalize_columns(df)
    df = _audit_and_normalize_labels(df)
    df = _clean_rows(df)

    print(f"Итоговое количество записей: {len(df)}")
    print("Распределение классов:")
    for label_id, count in df["sentiment"].value_counts().sort_index().items():
        share = count / len(df) * 100
        print(f"  класс {label_id}: {count:>7} ({share:.1f}%)")

    print("Примеры записей:")
    for label_id in sorted(df["sentiment"].unique()):
        sample = df[df["sentiment"] == label_id].iloc[0]["text"]
        shown = sample if len(sample) <= 110 else sample[:110] + "..."
        print(f"  [{label_id}] {shown}")

    return df


if __name__ == "__main__":
    load_dataset()