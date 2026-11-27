"""
Модуль абляционного эксперимента по улучшению модели.

Сеть и её гиперпараметры фиксированы для всех вариантов.
Изменяется только способ представления текста, что позволяет
однозначно приписать прирост качества изменению представления.

Варианты представления:
  V1 - словоформы, словесные униграммы и биграммы (базовая модель);
  V2 - леммы, словесные униграммы и биграммы (морфологическая нормализация);
  V3 - словоформы, символьные n-граммы 3-5 (косвенный учёт морфологии).

Значимость прироста проверяется парным критерием Макнемара.

Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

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
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.config import MODELS_DIR, REPORTS_DIR, ID_TO_LABEL
from src.data_loader import load_dataset
from src.preprocessing import prepare_corpus


# Гиперпараметры сети одинаковы для всех вариантов представления.
FIXED_HIDDEN = (128, 64)
FIXED_ALPHA = 1e-4
FIXED_LR = 1e-3
FIXED_BATCH = 256
FIXED_MAX_ITER = 40
FIXED_PATIENCE = 8

VARIANTS = [
    {
        "key": "V1_wordforms_word",
        "title": "V1: словоформы, словесные 1-2 граммы, 15000 признаков",
        "mode": "wordforms",
        "analyzer": "word",
        "ngram": (1, 2),
        "max_features": 15000,
        "is_baseline": True,
    },
    {
        "key": "V2_lemmas_word",
        "title": "V2: леммы, словесные 1-2 граммы, 15000 признаков",
        "mode": "lemmas",
        "analyzer": "word",
        "ngram": (1, 2),
        "max_features": 15000,
        "is_baseline": False,
    },
    {
        "key": "V3_wordforms_char",
        "title": "V3: словоформы, символьные 3-5 граммы, 50000 признаков",
        "mode": "wordforms",
        "analyzer": "char_wb",
        "ngram": (3, 5),
        "max_features": 50000,
        "is_baseline": False,
    },
]


def build_mlp():
    """Создаёт сеть с фиксированными гиперпараметрами."""
    return MLPClassifier(
        hidden_layer_sizes=FIXED_HIDDEN,
        activation="relu",
        solver="adam",
        alpha=FIXED_ALPHA,
        learning_rate_init=FIXED_LR,
        batch_size=FIXED_BATCH,
        max_iter=FIXED_MAX_ITER,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=FIXED_PATIENCE,
        tol=1e-4,
        random_state=42,
        verbose=False,
    )


def mcnemar_test(correct_a, correct_b):
    """
    Парный критерий Макнемара для сравнения двух классификаторов
    на одной и той же тестовой выборке.

    :param correct_a: булев массив верных ответов первой модели
    :param correct_b: булев массив верных ответов второй модели
    :return: словарь со статистикой, p-значением и числом расхождений
    """
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))

    if b + c == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0}

    statistic = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = float(chi2.sf(statistic, df=1))
    return {"b": b, "c": c, "statistic": float(statistic), "p_value": p_value}


def run_variant(variant, raw_train, raw_test, y_train, y_test, names):
    """Обучает и оценивает один вариант представления текста."""
    print("-" * 78)
    print(variant["title"])

    start_prep = time.time()
    tr_text = prepare_corpus(raw_train, variant["mode"])
    te_text = prepare_corpus(raw_test, variant["mode"])
    prep_seconds = time.time() - start_prep
    print(f"  подготовка текста: {prep_seconds:.1f} c")

    vectorizer = TfidfVectorizer(
        analyzer=variant["analyzer"],
        ngram_range=variant["ngram"],
        max_features=variant["max_features"],
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(tr_text)
    X_test = vectorizer.transform(te_text)
    print(f"  фактическое число признаков: {X_train.shape[1]}")

    model = build_mlp()
    start_fit = time.time()
    model.fit(X_train, y_train)
    fit_seconds = time.time() - start_fit

    pred = model.predict(X_test)
    correct = pred == y_test

    acc = accuracy_score(y_test, pred)
    f1_macro = f1_score(y_test, pred, average="macro")
    f1_per_class = f1_score(y_test, pred, average=None)

    print(f"  итераций: {len(model.loss_curve_)}, обучение: {fit_seconds:.1f} c")
    print(f"  Accuracy: {acc:.4f}   F1-macro: {f1_macro:.4f}")
    for name, value in zip(names, f1_per_class):
        print(f"  F1 {name:<10}: {value:.4f}")

    return {
        "key": variant["key"],
        "title": variant["title"],
        "representation": variant["mode"],
        "analyzer": variant["analyzer"],
        "ngram": str(variant["ngram"]),
        "features": int(X_train.shape[1]),
        "iterations": len(model.loss_curve_),
        "prep_seconds": round(prep_seconds, 1),
        "fit_seconds": round(fit_seconds, 1),
        "accuracy": round(float(acc), 4),
        "f1_macro": round(float(f1_macro), 4),
        "f1_negative": round(float(f1_per_class[0]), 4),
        "f1_neutral": round(float(f1_per_class[1]), 4),
        "f1_positive": round(float(f1_per_class[2]), 4),
        "is_baseline": variant["is_baseline"],
        "_model": model,
        "_vectorizer": vectorizer,
        "_pred": pred,
        "_correct": correct,
    }


def save_artifacts(result, version, y_test, names):
    """Сохраняет модель, векторизатор, метрики и отчёт указанной версии."""
    model_path = os.path.join(MODELS_DIR, f"model{version}.pkl")
    joblib.dump(result["_model"], model_path)

    vectorizer_path = os.path.join(MODELS_DIR, f"vectorizer_v{version}.pkl")
    joblib.dump(result["_vectorizer"], vectorizer_path)

    report = classification_report(y_test, result["_pred"], target_names=names, digits=4)
    matrix = confusion_matrix(y_test, result["_pred"])

    report_path = os.path.join(REPORTS_DIR, f"classification_report_v{version}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Model version: {version}\n")
        f.write(f"Configuration: {result['title']}\n")
        f.write(f"Representation: {result['representation']}\n")
        f.write(f"Accuracy: {result['accuracy']:.4f}\n")
        f.write(f"F1-macro: {result['f1_macro']:.4f}\n\n")
        f.write(report)
        f.write("\nConfusion matrix:\n")
        f.write(str(matrix))

    matrix_path = os.path.join(REPORTS_DIR, f"confusion_matrix_v{version}.csv")
    pd.DataFrame(matrix, index=names, columns=names).to_csv(matrix_path, encoding="utf-8-sig")

    metrics_path = os.path.join(MODELS_DIR, f"metrics_v{version}.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"Model version: {version}\n")
        f.write(f"Configuration: {result['title']}\n")
        f.write(f"Representation: {result['representation']}\n")
        f.write(f"Accuracy: {result['accuracy']:.4f}\n")
        f.write(f"F1-macro: {result['f1_macro']:.4f}\n")
        f.write(f"Target Accuracy: 0.70\n")
        f.write(f"Target achieved: {'Yes' if result['accuracy'] >= 0.70 else 'No'}\n")

    print(f"Сохранено: {model_path}")
    print(f"Сохранено: {vectorizer_path}")


def plot_results(results, baseline, best):
    """Строит графики сравнения вариантов представления."""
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
    ax.set_title("Влияние представления текста на качество классификации")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, value in enumerate(accs):
        ax.text(i - width / 2, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)
    for i, value in enumerate(f1s):
        ax.text(i + width / 2, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    path = os.path.join(REPORTS_DIR, "representation_metrics.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"График метрик сохранён: {path}")

    names = ["negative", "neutral", "positive"]
    before = [baseline["f1_" + n] for n in names]
    after = [best["f1_" + n] for n in names]
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, before, width, label="Model 1 (словоформы)")
    ax.bar(x + width / 2, after, width, label="Model 2 (улучшенное представление)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1-score")
    ax.set_title("Качество по классам: до и после изменения представления")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, value in enumerate(before):
        ax.text(i - width / 2, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)
    for i, value in enumerate(after):
        ax.text(i + width / 2, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    path = os.path.join(REPORTS_DIR, "representation_per_class_f1.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"График F1 по классам сохранён: {path}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for result, label in ((baseline, "Model 1"), (best, "Model 2")):
        model = result["_model"]
        axes[0].plot(range(1, len(model.loss_curve_) + 1), model.loss_curve_, label=label)
        if getattr(model, "validation_scores_", None):
            axes[1].plot(
                range(1, len(model.validation_scores_) + 1),
                model.validation_scores_,
                label=label,
            )
    axes[0].set_xlabel("Итерация")
    axes[0].set_ylabel("Функция потерь (обучение)")
    axes[0].set_title("Кривые обучения")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Итерация")
    axes[1].set_ylabel("Accuracy (валидация)")
    axes[1].set_title("Качество на валидации по итерациям")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(REPORTS_DIR, "representation_learning_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"График кривых обучения сохранён: {path}")


def main():
    print("=" * 78)
    print("АБЛЯЦИОННЫЙ ЭКСПЕРИМЕНТ: ВЛИЯНИЕ ПРЕДСТАВЛЕНИЯ ТЕКСТА")
    print("=" * 78)

    df = load_dataset()
    raw_texts = df["text"].tolist()
    labels = df["sentiment"].to_numpy()
    names = [ID_TO_LABEL[i] for i in sorted(ID_TO_LABEL)]

    raw_train, raw_test, y_train, y_test = train_test_split(
        raw_texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"Обучающая выборка: {len(raw_train)}, тестовая выборка: {len(raw_test)}")

    results = []
    for variant in VARIANTS:
        results.append(run_variant(variant, raw_train, raw_test, y_train, y_test, names))

    print()
    print("=" * 78)
    print("СРАВНИТЕЛЬНАЯ ТАБЛИЦА")
    print("=" * 78)
    rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    table = pd.DataFrame(rows)
    table_path = os.path.join(REPORTS_DIR, "representation_comparison.csv")
    table.to_csv(table_path, index=False, encoding="utf-8-sig")
    print(table[["key", "features", "accuracy", "f1_macro", "f1_negative", "f1_neutral", "f1_positive"]].to_string(index=False))
    print(f"Таблица сохранена: {table_path}")

    baseline = next(r for r in results if r["is_baseline"])
    candidates = [r for r in results if not r["is_baseline"]]
    best = max(candidates, key=lambda r: (r["f1_macro"], r["accuracy"]))

    n_test = len(y_test)
    se = float(np.sqrt(best["accuracy"] * (1 - best["accuracy"]) / n_test))
    test = mcnemar_test(baseline["_correct"], best["_correct"])

    print()
    print("=" * 78)
    print("ПРОВЕРКА ЗНАЧИМОСТИ УЛУЧШЕНИЯ")
    print("=" * 78)
    print(f"Базовая модель:      Accuracy {baseline['accuracy']:.4f}, F1-macro {baseline['f1_macro']:.4f}")
    print(f"Улучшенная модель:   {best['key']}, Accuracy {best['accuracy']:.4f}, F1-macro {best['f1_macro']:.4f}")
    print(f"Прирост Accuracy:    {best['accuracy'] - baseline['accuracy']:+.4f}")
    print(f"Прирост F1-macro:    {best['f1_macro'] - baseline['f1_macro']:+.4f}")
    print(f"Стандартная ошибка доли: {se:.4f}")
    print(f"Критерий Макнемара: b={test['b']}, c={test['c']}, "
          f"statistic={test['statistic']:.3f}, p-value={test['p_value']:.5f}")

    significant = test["p_value"] < 0.05
    improved = best["f1_macro"] > baseline["f1_macro"] and best["accuracy"] > baseline["accuracy"]

    if significant and improved:
        verdict = "Улучшение статистически значимо и подтверждено по обеим метрикам."
    elif improved:
        verdict = "Прирост по метрикам есть, но статистически не значим (p >= 0.05)."
    else:
        verdict = "Улучшение не подтверждено: прирост отсутствует или отрицателен."
    print(verdict)

    save_artifacts(baseline, 1, y_test, names)
    save_artifacts(best, 2, y_test, names)
    plot_results(results, baseline, best)

    summary_path = os.path.join(REPORTS_DIR, "improvement_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("УЛУЧШЕНИЕ МОДЕЛИ: ИЗМЕНЕНИЕ ПРЕДСТАВЛЕНИЯ ТЕКСТА\n\n")
        f.write(f"Базовая конфигурация: {baseline['title']}\n")
        f.write(f"Улучшенная конфигурация: {best['title']}\n\n")
        f.write(f"Accuracy до:      {baseline['accuracy']:.4f}\n")
        f.write(f"Accuracy после:   {best['accuracy']:.4f}\n")
        f.write(f"Прирост Accuracy: {best['accuracy'] - baseline['accuracy']:+.4f}\n\n")
        f.write(f"F1-macro до:      {baseline['f1_macro']:.4f}\n")
        f.write(f"F1-macro после:   {best['f1_macro']:.4f}\n")
        f.write(f"Прирост F1-macro: {best['f1_macro'] - baseline['f1_macro']:+.4f}\n\n")
        f.write("F1 по классам (до / после):\n")
        for name in ("negative", "neutral", "positive"):
            f.write(f"  {name:<10} {baseline['f1_' + name]:.4f} / {best['f1_' + name]:.4f}\n")
        f.write(f"\nСтандартная ошибка доли: {se:.4f}\n")
        f.write(f"Критерий Макнемара: p-value = {test['p_value']:.5f}\n")
        f.write(f"Вывод: {verdict}\n")
        f.write(f"Целевой уровень Accuracy 0.70 достигнут: "
                f"{'да' if best['accuracy'] >= 0.70 else 'нет'}\n")
    print(f"Вывод сохранён: {summary_path}")

    print()
    print("ЭКСПЕРИМЕНТ ЗАВЕРШЁН.")


if __name__ == "__main__":
    main()