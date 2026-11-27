"""
Модуль применения обученной модели.

Загружает модель, векторизатор и метаданные, применяет то же представление
текста, что использовалось при обучении, и выполняет предсказание
тональности отдельных сообщений и пакетную обработку.

Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

import json
import os

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.config import MODELS_DIR, ID_TO_LABEL, MODEL_VERSION
from src.preprocessing import prepare_corpus


def model_paths(version=None):
    """Возвращает пути к файлам модели, векторизатора и метаданных."""
    if version is None:
        version = MODEL_VERSION
    return (
        os.path.join(MODELS_DIR, f"model{version}.pkl"),
        os.path.join(MODELS_DIR, f"vectorizer_v{version}.pkl"),
        os.path.join(MODELS_DIR, f"model{version}_meta.json"),
    )


def load_trained_model(version=None):
    """
    Загружает модель, векторизатор и метаданные.

    :return: кортеж (model, vectorizer, meta)
    """
    model_path, vectorizer_path, meta_path = model_paths(version)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Модель не найдена: {model_path}. Сначала выполните обучение."
        )
    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(f"Векторизатор не найден: {vectorizer_path}")

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    meta = {"representation": "wordforms", "algorithm": "unknown"}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        print("Метаданные не найдены, используется представление по умолчанию: wordforms")

    print(f"Модель загружена: {model_path}")
    print(f"Алгоритм: {meta.get('algorithm')}, представление: {meta.get('representation')}")
    return model, vectorizer, meta


def _predict_proba(model, features):
    """Вычисляет вероятности классов для одиночной модели или ансамбля."""
    if isinstance(model, dict) and model.get("type") == "soft_voting":
        weights = model.get("weights", [1.0 / len(model["members"])] * len(model["members"]))
        total = float(sum(weights))
        proba = np.zeros((features.shape[0], len(ID_TO_LABEL)))
        for member, weight in zip(model["members"], weights):
            proba += (weight / total) * member.predict_proba(features)
        return proba

    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)

    decision = model.decision_function(features)
    if decision.ndim == 1:
        decision = np.column_stack([-decision, decision])
    shifted = decision - decision.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def predict_sentiment(model, vectorizer, text, meta=None):
    """
    Предсказывает тональность одного сообщения.

    :return: кортеж (метка класса, уверенность, словарь вероятностей)
    """
    if not isinstance(text, str) or not text.strip():
        return "undefined", 0.0, {}

    representation = (meta or {}).get("representation", "wordforms")
    processed = prepare_corpus([text], representation)[0]
    features = vectorizer.transform([processed])

    proba = _predict_proba(model, features)[0]
    prediction = int(np.argmax(proba))

    label = ID_TO_LABEL.get(prediction, "undefined")
    prob_dict = {
        ID_TO_LABEL.get(i, str(i)): float(p) for i, p in enumerate(proba)
    }
    return label, float(proba[prediction]), prob_dict


def predict_batch(model, vectorizer, texts, meta=None):
    """Пакетное предсказание тональности для списка сообщений."""
    if not texts:
        return []

    representation = (meta or {}).get("representation", "wordforms")
    processed = prepare_corpus(texts, representation)
    features = vectorizer.transform(processed)
    proba = _predict_proba(model, features)

    results = []
    for text, row in zip(texts, proba):
        prediction = int(np.argmax(row))
        results.append({
            "text": text,
            "label": ID_TO_LABEL.get(prediction, "undefined"),
            "confidence": float(row[prediction]),
            "probabilities": {
                ID_TO_LABEL.get(i, str(i)): float(p) for i, p in enumerate(row)
            },
        })
    return results


def evaluate_on_dataset(model, vectorizer, texts, labels, meta=None):
    """
    Оценивает качество модели на размеченной выборке.
    Применяется для проверки на реальных сообщениях об университете.
    """
    representation = (meta or {}).get("representation", "wordforms")
    processed = prepare_corpus(texts, representation)
    features = vectorizer.transform(processed)
    proba = _predict_proba(model, features)
    predicted = np.argmax(proba, axis=1)

    names = [ID_TO_LABEL[i] for i in sorted(ID_TO_LABEL)]
    accuracy = accuracy_score(labels, predicted)
    report = classification_report(labels, predicted, target_names=names, digits=4)
    matrix = confusion_matrix(labels, predicted)

    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(report)
    print("Матрица ошибок:")
    print(matrix)

    return {"accuracy": float(accuracy), "report": report, "confusion_matrix": matrix}


def main():
    """Демонстрация применения модели на контрольных примерах."""
    print("=" * 70)
    print("ПРИМЕНЕНИЕ ОБУЧЕННОЙ МОДЕЛИ")
    print("=" * 70)

    model, vectorizer, meta = load_trained_model()

    examples = [
        "Все совпадает, качество отличное, к покупке рекомендую!",
        "Качество плохое, пошив ужасный, ткань не соответствует фото.",
        "Пришли за 12 дней, трек отслеживался, запаха нет.",
        "Университет просто замечательный, очень довольна обучением!",
        "Столовые в новом корпусе ужасные, еда холодная.",
        "Пары отменили, пойду гулять.",
    ]

    for item in predict_batch(model, vectorizer, examples, meta):
        print("-" * 70)
        print(f"Текст: {item['text']}")
        print(f"Тональность: {item['label']}")
        print(f"Уверенность: {item['confidence']:.2%}")
        probs = ", ".join(f"{k}={v:.3f}" for k, v in item["probabilities"].items())
        print(f"Вероятности: {probs}")


if __name__ == "__main__":
    main()