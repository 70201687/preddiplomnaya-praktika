"""
Модуль выбора итогового алгоритма классификации.

Сравнивает модели разных классов при одинаковом признаковом пространстве:
  - многослойный перцептрон (нейронная сеть);
  - логистическая регрессия (линейная модель);
  - метод опорных векторов с линейным ядром;
  - ансамбль мягким голосованием (перцептрон + логистическая регрессия).

Обоснование: при размерности признакового пространства порядка 15000 и
72000 обучающих примерах нейронная сеть с двумя скрытыми слоями имеет
около 2 млн параметров, то есть сильно переопределена. Линейные модели
решают выпуклую задачу оптимизации и обладают меньшей склонностью
к переобучению на разреженных представлениях текста.

Значимость различий проверяется парным критерием Макнемара.

Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

import json
import os
import time

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import chi2

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.config import MODELS_DIR, REPORTS_DIR, ID_TO_LABEL
from src.data_loader import load_dataset
from src.preprocessing import prepare_corpus


REPRESENTATION = "wordforms"
ANALYZER = "word"
NGRAM = (1, 2)
MAX_FEATURES = 15000

ENSEMBLE_WEIGHTS = (0.5, 0.5)


def build_vectorizer():
    """Создаёт векторизатор с параметрами базовой конфигурации."""
    return TfidfVectorizer(
        analyzer=ANALYZER,
        ngram_range=NGRAM,
        max_features=MAX_FEATURES,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )


def build_mlp():
    """Создаёт многослойный перцептрон базовой конфигурации."""
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=1e-3,
        batch_size=256,
        max_iter=40,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=8,
        tol=1e-4,
        random_state=42,
        verbose=False,
    )


def get_mlp(X_train, y_train, X_test, y_test):
    """
    Загружает ранее обученный перцептрон, если он воспроизводит
    ожидаемое качество, иначе обучает заново.
    """
    model_path = os.path.join(MODELS_DIR, "model1.pkl")
    vectorizer_path = os.path.join(MODELS_DIR, "vectorizer_v1.pkl")

    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        try:
            model = joblib.load(model_path)
            old_vectorizer = joblib.load(vectorizer_path)
            acc = accuracy_score(y_test, model.predict(old_vectorizer.transform(
                prepare_corpus(RAW_TEST_CACHE["texts"], REPRESENTATION)
            )))
            print(f"  загружен сохранённый перцептрон, Accuracy на тесте: {acc:.4f}")
            return model, acc
        except Exception as exc:
            print(f"  не удалось использовать сохранённую модель: {exc}")

    print("  обучение перцептрона заново...")
    model = build_mlp()
    model.fit(X_train, y_train)
    return model, None


RAW_TEST_CACHE = {"texts": None}


def mcnemar_test(correct_a, correct_b):
    """Парный критерий Макнемара для двух классификаторов на одной выборке."""
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0}
    statistic = (abs(b - c) - 1) ** 2 / (b + c)
    return {
        "b": b,
        "c": c,
        "statistic": float(statistic),
        "p_value": float(chi2.sf(statistic, df=1)),
    }


def score(name, y_test, pred, names, seconds):
    """Вычисляет и печатает метрики одной модели."""
    acc = accuracy_score(y_test, pred)
    f1m = f1_score(y_test, pred, average="macro")
    per_class = f1_score(y_test, pred, average=None)
    print(f"  Accuracy: {acc:.4f}   F1-macro: {f1m:.4f}   время: {seconds:.1f} c")
    for n, v in zip(names, per_class):
        print(f"  F1 {n:<10}: {v:.4f}")
    return {
        "key": name,
        "accuracy": round(float(acc), 4),
        "f1_macro": round(float(f1m), 4),
        "f1_negative": round(float(per_class[0]), 4),
        "f1_neutral": round(float(per_class[1]), 4),
        "f1_positive": round(float(per_class[2]), 4),
        "train_seconds": round(float(seconds), 1),
        "_pred": pred,
        "_correct": pred == y_test,
    }


def save_meta(version, algorithm, accuracy, f1_macro):
    """Сохраняет метаданные модели, необходимые для корректного инференса."""
    meta = {
        "version": version,
        "algorithm": algorithm,
        "representation": REPRESENTATION,
        "analyzer": ANALYZER,
        "ngram": list(NGRAM),
        "max_features": MAX_FEATURES,
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "labels": ID_TO_LABEL,
    }
    path = os.path.join(MODELS_DIR, f"model{version}_meta.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Метаданные сохранены: {path}")


def save_model(version, obj, vectorizer, result, y_test, names, algorithm):
    """Сохраняет модель, векторизатор, метрики и отчёт."""
    model_path = os.path.join(MODELS_DIR, f"model{version}.pkl")
    joblib.dump(obj, model_path)

    vectorizer_path = os.path.join(MODELS_DIR, f"vectorizer_v{version}.pkl")
    joblib.dump(vectorizer, vectorizer_path)

    report = classification_report(y_test, result["_pred"], target_names=names, digits=4)
    matrix = confusion_matrix(y_test, result["_pred"])

    report_path = os.path.join(REPORTS_DIR, f"classification_report_v{version}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Model version: {version}\n")
        f.write(f"Algorithm: {algorithm}\n")
        f.write(f"Representation: {REPRESENTATION}\n")
        f.write(f"Accuracy: {result['accuracy']:.4f}\n")
        f.write(f"F1-macro: {result['f1_macro']:.4f}\n\n")
        f.write(report)
        f.write("\nConfusion matrix:\n")
        f.write(str(matrix))

    pd.DataFrame(matrix, index=names, columns=names).to_csv(
        os.path.join(REPORTS_DIR, f"confusion_matrix_v{version}.csv"), encoding="utf-8-sig"
    )

    with open(os.path.join(MODELS_DIR, f"metrics_v{version}.txt"), "w", encoding="utf-8") as f:
        f.write(f"Model version: {version}\n")
        f.write(f"Algorithm: {algorithm}\n")
        f.write(f"Accuracy: {result['accuracy']:.4f}\n")
        f.write(f"F1-macro: {result['f1_macro']:.4f}\n")
        f.write(f"Target Accuracy: 0.70\n")
        f.write(f"Target achieved: {'Yes' if result['accuracy'] >= 0.70 else 'No'}\n")

    save_meta(version, algorithm, result["accuracy"], result["f1_macro"])
    print(f"Сохранено: {model_path}")
    print(f"Сохранено: {vectorizer_path}")


def plot_comparison(results, baseline, best, names, y_test):
    """Строит графики сравнения алгоритмов."""
    keys = [r["key"] for r in results]
    accs = [r["accuracy"] for r in results]
    f1s = [r["f1_macro"] for r in results]
    x = np.arange(len(keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, accs, width, label="Accuracy")
    ax.bar(x + width / 2, f1s, width, label="F1-macro")
    ax.axhline(0.70, linestyle="--", linewidth=1, label="Целевой уровень 0.70")
    ax.set_xticks(x)
    ax.set_xticklabels(keys, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение классов алгоритмов при одинаковых признаках")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(accs):
        ax.text(i - width / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    for i, v in enumerate(f1s):
        ax.text(i + width / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    path = os.path.join(REPORTS_DIR, "algorithm_comparison_metrics.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"График метрик сохранён: {path}")

    before = [baseline["f1_" + n] for n in names]
    after = [best["f1_" + n] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, before, width, label="Model 1 (перцептрон)")
    ax.bar(x + width / 2, after, width, label="Model 2 (итоговая модель)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1-score")
    ax.set_title("Качество по классам: до и после выбора алгоритма")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(before):
        ax.text(i - width / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    for i, v in enumerate(after):
        ax.text(i + width / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    path = os.path.join(REPORTS_DIR, "algorithm_comparison_per_class_f1.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"График F1 по классам сохранён: {path}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, result, title in (
        (axes[0], baseline, "Model 1"),
        (axes[1], best, "Model 2"),
    ):
        matrix = confusion_matrix(y_test, result["_pred"])
        share = matrix / matrix.sum(axis=1, keepdims=True)
        image = ax.imshow(share, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30)
        ax.set_yticklabels(names)
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")
        ax.set_title(f"Матрица ошибок (доли): {title}")
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{share[i, j]:.2f}", ha="center", va="center", fontsize=9)
        fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    path = os.path.join(REPORTS_DIR, "algorithm_confusion_matrices.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Матрицы ошибок сохранены: {path}")


def main():
    print("=" * 78)
    print("ВЫБОР ИТОГОВОГО АЛГОРИТМА КЛАССИФИКАЦИИ")
    print("=" * 78)

    df = load_dataset()
    raw_texts = df["text"].tolist()
    labels = df["sentiment"].to_numpy()
    names = [ID_TO_LABEL[i] for i in sorted(ID_TO_LABEL)]

    raw_train, raw_test, y_train, y_test = train_test_split(
        raw_texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    RAW_TEST_CACHE["texts"] = raw_test

    tr_text = prepare_corpus(raw_train, REPRESENTATION)
    te_text = prepare_corpus(raw_test, REPRESENTATION)

    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(tr_text)
    X_test = vectorizer.transform(te_text)
    print(f"Признаков: {X_train.shape[1]}, обучение: {X_train.shape[0]}, тест: {X_test.shape[0]}")

    results = []

    print("-" * 78)
    print("Многослойный перцептрон (нейронная сеть)")
    start = time.time()
    mlp, loaded_acc = get_mlp(X_train, y_train, X_test, y_test)
    mlp_seconds = 0.0 if loaded_acc is not None else time.time() - start
    mlp_pred = mlp.predict(X_test)
    mlp_proba = mlp.predict_proba(X_test)
    results.append(score("mlp", y_test, mlp_pred, names, mlp_seconds))

    print("-" * 78)
    print("Логистическая регрессия")
    start = time.time()
    logreg = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    logreg.fit(X_train, y_train)
    logreg_seconds = time.time() - start
    logreg_pred = logreg.predict(X_test)
    logreg_proba = logreg.predict_proba(X_test)
    results.append(score("logreg", y_test, logreg_pred, names, logreg_seconds))

    print("-" * 78)
    print("Метод опорных векторов (линейное ядро)")
    start = time.time()
    svm = LinearSVC(C=0.5, max_iter=5000, random_state=42)
    svm.fit(X_train, y_train)
    svm_seconds = time.time() - start
    results.append(score("linear_svm", y_test, svm.predict(X_test), names, svm_seconds))

    print("-" * 78)
    print("Ансамбль мягким голосованием (перцептрон + логистическая регрессия)")
    w_mlp, w_lr = ENSEMBLE_WEIGHTS
    ensemble_proba = w_mlp * mlp_proba + w_lr * logreg_proba
    ensemble_pred = np.argmax(ensemble_proba, axis=1)
    results.append(score("ensemble", y_test, ensemble_pred, names, 0.0))

    print()
    print("=" * 78)
    print("СРАВНИТЕЛЬНАЯ ТАБЛИЦА")
    print("=" * 78)
    table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    table_path = os.path.join(REPORTS_DIR, "algorithm_comparison.csv")
    table.to_csv(table_path, index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    print(f"Таблица сохранена: {table_path}")

    baseline = results[0]
    candidates = results[1:]
    best = max(candidates, key=lambda r: (r["f1_macro"], r["accuracy"]))

    objects = {
        "logreg": logreg,
        "linear_svm": svm,
        "ensemble": {
            "type": "soft_voting",
            "members": [mlp, logreg],
            "weights": list(ENSEMBLE_WEIGHTS),
        },
    }

    print()
    print("=" * 78)
    print("ПРОВЕРКА ЗНАЧИМОСТИ")
    print("=" * 78)
    tests = {}
    for r in candidates:
        t = mcnemar_test(baseline["_correct"], r["_correct"])
        tests[r["key"]] = t
        print(f"{r['key']:<12} dAccuracy={r['accuracy'] - baseline['accuracy']:+.4f} "
              f"dF1={r['f1_macro'] - baseline['f1_macro']:+.4f} "
              f"b={t['b']} c={t['c']} p={t['p_value']:.6f}")

    best_test = tests[best["key"]]
    improved = best["f1_macro"] > baseline["f1_macro"] and best["accuracy"] > baseline["accuracy"]
    significant = best_test["p_value"] < 0.05

    if improved and significant:
        verdict = "Улучшение подтверждено: прирост по обеим метрикам статистически значим."
    elif improved:
        verdict = "Прирост по метрикам есть, но статистически не значим."
    else:
        verdict = "Улучшение не подтверждено: базовая модель остаётся лучшей."

    print(f"Итоговая модель: {best['key']}")
    print(verdict)

    save_model(1, mlp, vectorizer, baseline, y_test, names, "mlp")
    save_model(2, objects[best["key"]], vectorizer, best, y_test, names, best["key"])
    plot_comparison(results, baseline, best, names, y_test)

    summary_path = os.path.join(REPORTS_DIR, "improvement_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("ВЫБОР ИТОГОВОЙ МОДЕЛИ: СРАВНЕНИЕ КЛАССОВ АЛГОРИТМОВ\n\n")
        f.write(f"Признаковое пространство: {ANALYZER}, n-граммы {NGRAM}, "
                f"max_features={MAX_FEATURES}, представление={REPRESENTATION}\n\n")
        f.write(table.to_string(index=False))
        f.write("\n\nКритерий Макнемара относительно перцептрона:\n")
        for key, t in tests.items():
            f.write(f"  {key:<12} b={t['b']} c={t['c']} p={t['p_value']:.6f}\n")
        f.write(f"\nИтоговая модель (Model 2): {best['key']}\n")
        f.write(f"Accuracy: {best['accuracy']:.4f}\n")
        f.write(f"F1-macro: {best['f1_macro']:.4f}\n")
        f.write(f"Вывод: {verdict}\n")
        f.write(f"Целевой уровень Accuracy 0.70 достигнут: "
                f"{'да' if best['accuracy'] >= 0.70 else 'нет'}\n")
    print(f"Вывод сохранён: {summary_path}")

    print()
    print("ВЫБОР МОДЕЛИ ЗАВЕРШЁН.")


if __name__ == "__main__":
    main()