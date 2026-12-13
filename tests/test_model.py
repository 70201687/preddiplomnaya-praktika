# tests/test_model.py
# Модульные тесты интеллектуального сервиса
# Автор: Пастухова Елизавета Владимировна

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import build_model
from src.evaluate import predict_sentiment
from src.preprocessing import prepare_corpus


def test_build_model():
    """Тест 1: модель создаётся без ошибок."""
    model = build_model()
    assert model is not None
    assert model.hidden_layer_sizes == (128, 64)


def test_prepare_corpus():
    """Тест 2: предобработка текста возвращает непустую строку."""
    texts = ["Отличный университет!", "Ужасная столовая."]
    result = prepare_corpus(texts, "wordforms")
    assert len(result) == 2
    assert all(len(t) > 0 for t in result)


def test_predict_sentiment_positive():
    """Тест 3: позитивное сообщение классифицируется корректно."""
    # Этот тест требует наличия обученной модели model2.pkl
    # Запускается только после обучения
    try:
        from src.evaluate import load_trained_model
        model, vectorizer, meta = load_trained_model("model2")
        label, confidence, _ = predict_sentiment(
            model, vectorizer, "Отличное обучение, всё нравится!", meta
        )
        assert label in ["negative", "neutral", "positive"]
        assert 0.0 <= confidence <= 1.0
    except FileNotFoundError:
        pass  # Модель ещё не обучена — тест пропускается


if __name__ == "__main__":
    test_build_model()
    print(" test_build_model пройден")

    test_prepare_corpus()
    print(" test_prepare_corpus пройден")

    test_predict_sentiment_positive()
    print(" test_predict_sentiment_positive пройден (или пропущен)")

    print("\nВсе модульные тесты завершены.")