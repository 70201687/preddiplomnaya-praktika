"""
Модуль предобработки текста.

Реализует два варианта представления текста для абляционного эксперимента:
  1) словоформы (без нормализации) - базовое представление;
  2) леммы (морфологическая нормализация) - улучшенное представление.

Обоснование: русский язык обладает богатой морфологией, из-за чего одна
лексема порождает множество словоформ. В векторной модели TF-IDF каждая
словоформа получает отдельный признак, что фрагментирует сигнал и снижает
обобщающую способность модели. Лемматизация объединяет словоформы одной
лексемы в единый признак.

Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

import os
import re

import joblib

from src.config import DATA_DIR


URL_PATTERN = re.compile(r"http\S+|www\S+", re.IGNORECASE)
HTML_PATTERN = re.compile(r"<.*?>")
MENTION_PATTERN = re.compile(r"@\w+")
SPACES_PATTERN = re.compile(r"\s+")
TOKEN_PATTERN = re.compile(r"[а-яёa-z]+", re.IGNORECASE)

MORPH_CACHE_PATH = os.path.join(DATA_DIR, "lemma_cache.pkl")

_morph = None
_lemma_cache = {}


def clean_text(text):
    """
    Базовая очистка текста.
    Удаляет ссылки, HTML-теги и упоминания пользователей.
    Сохраняет пунктуацию, цифры и эмодзи, поскольку в сообщениях
    социальных сетей они несут эмоциональную нагрузку.
    """
    if not isinstance(text, str):
        return ""

    text = URL_PATTERN.sub(" ", text)
    text = HTML_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = text.lower()
    text = SPACES_PATTERN.sub(" ", text).strip()
    return text


def preprocess_text(text):
    """
    Предобработка по умолчанию (базовое представление - словоформы).
    Используется при обучении базовой модели и при применении модели,
    поэтому должна вызываться одинаково на обучении и на инференсе.
    """
    return clean_text(text)


def _get_morph():
    """Ленивая инициализация морфологического анализатора."""
    global _morph
    if _morph is None:
        try:
            import pymorphy3
        except ImportError as exc:
            raise ImportError(
                "Библиотека pymorphy3 не установлена. "
                "Выполните: python -m pip install pymorphy3 pymorphy3-dicts-ru"
            ) from exc
        _morph = pymorphy3.MorphAnalyzer()
    return _morph


def _load_lemma_cache():
    """Загружает кэш лемм с диска для ускорения повторных запусков."""
    global _lemma_cache
    if _lemma_cache:
        return
    if os.path.exists(MORPH_CACHE_PATH):
        try:
            _lemma_cache = joblib.load(MORPH_CACHE_PATH)
            print(f"Кэш лемм загружен: {len(_lemma_cache)} словоформ")
        except Exception:
            _lemma_cache = {}


def save_lemma_cache():
    """Сохраняет кэш лемм на диск."""
    if _lemma_cache:
        joblib.dump(_lemma_cache, MORPH_CACHE_PATH)
        print(f"Кэш лемм сохранён: {len(_lemma_cache)} словоформ")


def lemma_of_word(word):
    """
    Возвращает нормальную форму слова.
    Кэширование по словоформе даёт кратное ускорение, поскольку
    число уникальных словоформ на порядок меньше числа токенов в корпусе.
    """
    if word in _lemma_cache:
        return _lemma_cache[word]

    morph = _get_morph()
    lemma = morph.parse(word)[0].normal_form
    _lemma_cache[word] = lemma
    return lemma


def lemmatize_text(text):
    """
    Предобработка с морфологической нормализацией (улучшенное представление).
    Служебные частицы, включая отрицания 'не' и 'ни', сохраняются отдельными
    токенами, чтобы биграммы могли encode отрицание ('не понравилось').
    """
    cleaned = clean_text(text)
    if not cleaned:
        return ""

    _load_lemma_cache()

    def replace(match):
        return lemma_of_word(match.group(0))

    return TOKEN_PATTERN.sub(replace, cleaned)


def prepare_corpus(texts, mode="wordforms"):
    """
    Готовит корпус в заданном представлении.

    :param texts: список исходных текстов
    :param mode: 'wordforms' - словоформы, 'lemmas' - леммы
    :return: список обработанных текстов
    """
    if mode == "wordforms":
        return [preprocess_text(t) for t in texts]
    if mode == "lemmas":
        result = [lemmatize_text(t) for t in texts]
        save_lemma_cache()
        return result
    raise ValueError(f"Неизвестный режим представления: {mode}")