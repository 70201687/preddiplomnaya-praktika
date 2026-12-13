import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

print("=" * 60)
print("ОБУЧЕНИЕ MODEL3")
print("=" * 60)

# === ШАГ 1: Загрузка данных ===
print("\n[1] Загрузка данных...")

# MOOCs отзывы
df_moocs = pd.read_csv('moocs_for_training.csv', encoding='utf-8-sig')
print(f"  ✅ MOOCs: {len(df_moocs)} строк")

# SentiRuEval
df_senti = pd.read_csv('data/sentirueval_clean.csv', encoding='utf-8-sig')
print(f"  ✅ SentiRuEval: {len(df_senti)} строк")

# Объединяем
df_all = pd.concat([df_moocs, df_senti], ignore_index=True)
print(f"  📊 Всего: {len(df_all)} строк")

# Очистка
df_all = df_all.dropna(subset=['text', 'true_label'])
df_all['text'] = df_all['text'].astype(str).str.strip()
df_all['true_label'] = df_all['true_label'].astype(str).str.strip().str.lower()
valid = ['positive', 'negative', 'neutral']
df_all = df_all[df_all['true_label'].isin(valid)]
df_all = df_all[df_all['text'].str.len() > 10]
df_all = df_all.drop_duplicates(subset=['text'])

print(f"  После очистки: {len(df_all)} строк")
print(f"\n  Распределение классов:")
print(df_all['true_label'].value_counts())

# === ШАГ 2: Разбиение ===
print("\n[2] Разбиение на train/test...")
X_train, X_test, y_train, y_test = train_test_split(
    df_all['text'], df_all['true_label'],
    test_size=0.2, random_state=42, stratify=df_all['true_label']
)
print(f"  train: {len(X_train)}, test: {len(X_test)}")

# === ШАГ 3: Векторизация ===
print("\n[3] Векторизация TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=25000, ngram_range=(1, 2),
    sublinear_tf=True, min_df=2, max_df=0.95,
    strip_accents='unicode', dtype=np.float32
)
X_tr = vectorizer.fit_transform(X_train)
X_te = vectorizer.transform(X_test)
print(f"  Признаков: {X_tr.shape[1]}")

# === ШАГ 4: Обучение ===
print("\n[4] Обучение MLP...")
model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    max_iter=500, random_state=42,
    early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=30, learning_rate='adaptive',
    learning_rate_init=0.001
)
print("  Обучение...")
model.fit(X_tr, y_train)
print(f"  ✅ Итераций: {model.n_iter_}")

# === ШАГ 5: Тестирование ===
print("\n[5] Метрики на объединённом тесте...")
y_pred = model.predict(X_te)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='macro')
print(f"  Accuracy: {acc:.4f}")
print(f"  F1-macro: {f1:.4f}")

# === ШАГ 6: Тест на целевом домене ===
print("\n[6] Тест на целевом домене (МУИВ)...")
df_target = pd.read_csv('target_domain_test_fixed.csv', encoding='utf-8-sig')
df_target = df_target.dropna(subset=['text', 'true_label'])
df_target['true_label'] = df_target['true_label'].astype(str).str.strip().str.lower()
df_target = df_target[df_target['true_label'].isin(valid)]

X_target = vectorizer.transform(df_target['text'].astype(str))
y_true_target = df_target['true_label']
y_pred_target = model.predict(X_target)

acc_target = accuracy_score(y_true_target, y_pred_target)
f1_target = f1_score(y_true_target, y_pred_target, average='macro')

print(f"  ✅ Записей: {len(df_target)}")
print(f"  >>> Accuracy на МУИВ: {acc_target:.4f}")
print(f"  >>> F1-macro на МУИВ: {f1_target:.4f}")
print("\n  Classification Report:")
print(classification_report(y_true_target, y_pred_target))

# === ШАГ 7: Сохранение ===
print("\n[7] Сохранение модели...")
os.makedirs('models', exist_ok=True)

joblib.dump(model, 'models/model3.pkl')
joblib.dump(vectorizer, 'models/vectorizer_v3.pkl')

meta = {
    "version": 3,
    "algorithm": "mlp",
    "representation": "wordforms",
    "analyzer": "word",
    "ngram": [1, 2],
    "max_features": 25000,
    "accuracy": round(acc_target, 4),
    "f1_macro": round(f1_target, 4),
    "labels": {"0": "negative", "1": "neutral", "2": "positive"},
    "training_corpus": "SentiRuEval + MOOCs",
    "training_size": len(df_all),
    "target_domain_accuracy": round(acc_target, 4),
    "target_domain_size": len(df_target)
}
with open('models/model3_meta.json', 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("  ✅ models/model3.pkl")
print("  ✅ models/vectorizer_v3.pkl")
print("  ✅ models/model3_meta.json")

print("\n" + "=" * 60)
print("ГОТОВО! Теперь перезапусти Streamlit.")
print("=" * 60)