"""
Модуль обучения нейронной сети.
Загружает данные, обучает многослойный перцептрон, оценивает качество
и сохраняет модель, векторизатор, метрики, матрицу ошибок и кривую обучения.
Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.config import (
    MODELS_DIR,
    REPORTS_DIR,
    ID_TO_LABEL,
    MODEL_VERSION,
    MAX_FEATURES,
    NGRAM_RANGE,
)
from src.data_loader import load_dataset
from src.preprocessing import preprocess_text
from src.vectorization import build_vectorizer, texts_to_features
from src.model import build_model


def prepare_data():
    """Загрузка, предобработка, векторизация и разделение данных."""
    print("=" * 70)
    print("ШАГ 1: ПОДГОТОВКА ДАННЫХ")
    print("=" * 70)

    df = load_dataset()

    print("Предобработка текста...")
    texts = [preprocess_text(t) for t in df["text"].tolist()]
    labels = df["sentiment"].to_numpy()

    non_empty = sum(1 for t in texts if len(t.split()) > 0)
    print(f"Непустых текстов после очистки: {non_empty} из {len(texts)}")

    print("Векторизация TF-IDF...")
    vectorizer = build_vectorizer(texts, max_features=MAX_FEATURES)
    X = texts_to_features(vectorizer, texts)
    print(f"Размер матрицы признаков: {X.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"Обучающая выборка: {X_train.shape[0]}")
    print(f"Тестовая выборка: {X_test.shape[0]}")

    majority = np.bincount(y_test).max() / len(y_test)
    print(f"Базовый уровень (мажоритарный класс): {majority:.4f}")

    return X_train, X_test, y_train, y_test, vectorizer


def train(X_train, y_train):
    """Обучение нейронной сети."""
    print()
    print("=" * 70)
    print(f"ШАГ 2: ОБУЧЕНИЕ НЕЙРОННОЙ СЕТИ (версия {MODEL_VERSION})")
    print("=" * 70)

    model = build_model()
    model.fit(X_train, y_train)
    print("Обучение завершено.")
    return model


def evaluate(model, X_test, y_test):
    """Оценка качества и сохранение артефактов для отчёта."""
    print()
    print("=" * 70)
    print("ШАГ 3: ОЦЕНКА КАЧЕСТВА")
    print("=" * 70)

    y_pred = model.predict(X_test)
    names = [ID_TO_LABEL[i] for i in sorted(ID_TO_LABEL)]

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    print(f"Accuracy:     {acc:.4f} ({acc * 100:.2f}%)")
    print(f"F1-macro:     {f1_macro:.4f}")
    print(f"F1-weighted:  {f1_weighted:.4f}")
    print()

    report = classification_report(y_test, y_pred, target_names=names, digits=4)
    print(report)

    cm = confusion_matrix(y_test, y_pred)
    print("Матрица ошибок (строки - истинный класс, столбцы - предсказанный):")
    print(cm)

    if acc >= 0.70:
        print("Целевой показатель Accuracy >= 70% ДОСТИГНУТ.")
    else:
        print("Целевой показатель Accuracy >= 70% НЕ достигнут.")

    report_path = os.path.join(REPORTS_DIR, f"classification_report_v{MODEL_VERSION}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Model version: {MODEL_VERSION}\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"F1-macro: {f1_macro:.4f}\n")
        f.write(f"F1-weighted: {f1_weighted:.4f}\n\n")
        f.write(report)
        f.write("\nConfusion matrix:\n")
        f.write(str(cm))
    print(f"Отчёт сохранён: {report_path}")

    cm_path = os.path.join(REPORTS_DIR, f"confusion_matrix_v{MODEL_VERSION}.csv")
    pd.DataFrame(cm, index=names, columns=names).to_csv(cm_path, encoding="utf-8-sig")
    print(f"Матрица ошибок сохранена: {cm_path}")

    save_learning_curve(model)

    return acc, f1_macro, f1_weighted


def save_learning_curve(model):
    """Сохранение кривой обучения (требуется для отчёта)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен, кривая обучения не построена.")
        return

    if not hasattr(model, "loss_curve_"):
        print("У модели нет истории обучения.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(range(1, len(model.loss_curve_) + 1), model.loss_curve_)
    axes[0].set_xlabel("Итерация")
    axes[0].set_ylabel("Функция потерь")
    axes[0].set_title("Кривая обучения (loss)")
    axes[0].grid(True)

    if hasattr(model, "validation_scores_") and model.validation_scores_:
        axes[1].plot(range(1, len(model.validation_scores_) + 1), model.validation_scores_)
        axes[1].set_xlabel("Итерация")
        axes[1].set_ylabel("Accuracy на валидации")
        axes[1].set_title("Кривая качества на валидации")
        axes[1].grid(True)

    fig.tight_layout()
    path = os.path.join(REPORTS_DIR, f"learning_curve_v{MODEL_VERSION}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Кривая обучения сохранена: {path}")


def save_artifacts(model, vectorizer, acc, f1_macro, f1_weighted):
    """Сохранение модели, векторизатора и метрик."""
    print()
    print("=" * 70)
    print("ШАГ 4: СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
    print("=" * 70)

    model_path = os.path.join(MODELS_DIR, f"model{MODEL_VERSION}.pkl")
    joblib.dump(model, model_path)
    print(f"Модель сохранена: {model_path}")

    vectorizer_path = os.path.join(MODELS_DIR, f"vectorizer_v{MODEL_VERSION}.pkl")
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Векторизатор сохранён: {vectorizer_path}")

    metrics_path = os.path.join(MODELS_DIR, f"metrics_v{MODEL_VERSION}.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"Model version: {MODEL_VERSION}\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"F1-macro: {f1_macro:.4f}\n")
        f.write(f"F1-weighted: {f1_weighted:.4f}\n")
        f.write(f"Target Accuracy: 0.70\n")
        f.write(f"Target achieved: {'Yes' if acc >= 0.70 else 'No'}\n")
    print(f"Метрики сохранены: {metrics_path}")


def main():
    print()
    print("ОБУЧЕНИЕ МОДЕЛИ АНАЛИЗА ТОНАЛЬНОСТИ")
    print()
    try:
        X_train, X_test, y_train, y_test, vectorizer = prepare_data()
        model = train(X_train, y_train)
        acc, f1_macro, f1_weighted = evaluate(model, X_test, y_test)
        save_artifacts(model, vectorizer, acc, f1_macro, f1_weighted)
        print()
        print("ПАЙПЛАЙН ЗАВЕРШЁН.")
    except Exception as exc:
        print(f"Ошибка: {type(exc).__name__}: {exc}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()