"""
Модуль векторизации текста.
Преобразует тексты в числовые признаки методом TF-IDF.
Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import MODELS_DIR, MODEL_VERSION, MAX_FEATURES, NGRAM_RANGE

VECTORIZER_PATH = os.path.join(MODELS_DIR, f"vectorizer_v{MODEL_VERSION}.pkl")


def build_vectorizer(texts, max_features=None, ngram_range=None):
    """
    Создаёт и обучает TF-IDF векторизатор.

    :param texts: список очищенных текстов
    :param max_features: максимальный размер словаря признаков
    :param ngram_range: диапазон n-грамм (1,1) - только слова, (1,2) - слова и пары
    :return: обученный TfidfVectorizer
    """
    if max_features is None:
        max_features = MAX_FEATURES
    if ngram_range is None:
        ngram_range = NGRAM_RANGE

    print(f"Параметры TF-IDF: max_features={max_features}, ngram_range={ngram_range}")

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    vectorizer.fit(texts)

    print(f"Размер словаря: {len(vectorizer.vocabulary_)}")
    return vectorizer


def texts_to_features(vectorizer, texts):
    """Преобразует тексты в разреженную матрицу признаков TF-IDF."""
    return vectorizer.transform(texts)


def save_vectorizer(vectorizer, path=None):
    """Сохраняет векторизатор на диск."""
    path = path or VECTORIZER_PATH
    joblib.dump(vectorizer, path)
    print(f"Векторизатор сохранён: {path}")


def load_vectorizer(path=None):
    """Загружает векторизатор с диска."""
    path = path or VECTORIZER_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Векторизатор не найден: {path}")
    return joblib.load(path)