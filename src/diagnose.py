"""
Модуль диагностики предсказаний.
Показывает, какие слова текста присутствуют в словаре обученной модели,
а какие остались вне словаря, и выводит вероятности классов.
Применяется для анализа причин ошибок на целевом домене.

Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

import os
import re
import sys

from src.config import MODELS_DIR
from src.evaluate import load_trained_model, predict_sentiment
from src.preprocessing import preprocess_text


def diagnose(text, version=None):
    """Разбирает текст: покрытие словарём, вероятности, вклад известных слов."""
    versions = sorted(
        int(name[5:-4]) for name in os.listdir(MODELS_DIR)
        if name.startswith("model") and name.endswith(".pkl") and name[5:-4].isdigit()
    )
    if version is None:
        version = versions[-1]

    model, vectorizer, meta = load_trained_model(version)
    vocabulary = vectorizer.vocabulary_

    cleaned = preprocess_text(text)
    words = re.findall(r"[а-яёa-z]+", cleaned.lower())

    known = [w for w in words if w in vocabulary]
    unknown = [w for w in words if w not in vocabulary]
    coverage = len(known) / len(words) if words else 0.0

    label, confidence, probabilities = predict_sentiment(model, vectorizer, text, meta)

    print("=" * 70)
    print(f"Текст: {text}")
    print("=" * 70)
    print(f"Всего слов: {len(words)}")
    print(f"Знакомых модели: {len(known)} ({coverage * 100:.1f}%)")
    print(f"Вне словаря: {len(unknown)}")
    print()
    print(f"Знакомые слова: {', '.join(known) if known else 'нет'}")
    print(f"Вне словаря: {', '.join(unknown) if unknown else 'нет'}")
    print()
    print(f"Предсказание: {label}, уверенность {confidence * 100:.2f}%")
    for name, value in probabilities.items():
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        diagnose(" ".join(sys.argv[1:]))
    else:
        text = input("Введите текст сообщения: ")
        diagnose(text)