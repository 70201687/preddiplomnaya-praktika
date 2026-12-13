import pandas as pd
import numpy as np
import glob
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib

print("=" * 70)
print("ФИНАЛЬНОЕ ПЕРЕОБУЧЕНИЕ МОДЕЛИ")
print("=" * 70)

# === ШАГ 1: СБОР ВСЕХ РАЗМЕЧЕННЫХ ДАННЫХ ===
print("\n[1] Сбор датасетов...")

possible_files = [
    'moocs_for_training.csv',
    'data/sentirueval_clean.csv',
]

dfs = []
for pattern in possible_files:
    for f in glob.glob(pattern):
        try:
            df = pd.read_csv(f, encoding='utf-8-sig')
            # нормализуем колонки
            df.columns = [c.strip().lower() for c in df.columns]
            if 'text' not in df.columns and 'message' in df.columns:
                df = df.rename(columns={'message': 'text'})
            if 'true_label' not in df.columns and 'sentiment' in df.columns:
                df = df.rename(columns={'sentiment': 'true_label'})
            if 'text' in df.columns and 'true_label' in df.columns:
                df['source_file'] = os.path.basename(f)
                dfs.append(df[['text', 'true_label', 'source_file']])
                print(f"  + {f}: {len(df)} строк")
        except Exception as e:
            print(f"  ! {f}: {e}")

if not dfs:
    print("ОШИБКА: не найдено ни одного файла с колонками text и true_label")
    exit()

df_all = pd.concat(dfs, ignore_index=True)
print(f"\n  Всего записей до очистки: {len(df_all)}")

# Очистка
df_all = df_all.dropna(subset=['text', 'true_label'])
df_all['text'] = df_all['text'].astype(str).str.strip()
df_all['true_label'] = df_all['true_label'].astype(str).str.strip().str.lower()
valid = ['positive', 'negative', 'neutral']
df_all = df_all[df_all['true_label'].isin(valid)]
df_all = df_all[df_all['text'].str.len() > 10]
df_all = df_all.drop_duplicates(subset=['text'])

print(f"  После очистки и дедупликации: {len(df_all)}")
print("\n  Распределение классов:")
print(df_all['true_label'].value_counts())

# === ШАГ 2: РАЗБИЕНИЕ ===
print("\n[2] Разбиение на train/test...")
X_train, X_test, y_train, y_test = train_test_split(
    df_all['text'], df_all['true_label'],
    test_size=0.2, random_state=42, stratify=df_all['true_label']
)
print(f"  train: {len(X_train)}, test: {len(X_test)}")

# === ШАГ 3: TF-IDF ===
print("\n[3] Векторизация TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=25000, ngram_range=(1, 2),
    sublinear_tf=True, min_df=2, max_df=0.95,
    strip_accents='unicode', dtype=np.float32
)
X_tr = vectorizer.fit_transform(X_train)
X_te = vectorizer.transform(X_test)
print(f"  Признаков: {X_tr.shape[1]}")

# === ШАГ 4: ОБУЧЕНИЕ ===
print("\n[4] Обучение MLP (может занять 5-15 минут)...")
model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    max_iter=500, random_state=42,
    early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=30, learning_rate='adaptive',
    learning_rate_init=0.001
)
model.fit(X_tr, y_train)
print(f"  Итераций: {model.n_iter_}")

# === ШАГ 6: ЦЕЛЕВОЙ ДОМЕН (МУИВ) ===
print("\n[6] Тест на целевом домене (МУИВ)...")

target_files = [
    'target_domain_test_fixed.csv',
    'target_domain_test_utf8.csv',
    'target_domain_test.csv'
]

target_loaded = False
for tf in target_files:
    if not os.path.exists(tf):
        continue

    try:
        # Пробуем разные разделители и кодировки
        df_t = None
        for sep in [',', ';', '\t']:
            for enc in ['utf-8-sig', 'utf-8', 'windows-1251']:
                try:
                    df_t = pd.read_csv(tf, sep=sep, encoding=enc)
                    if 'text' in df_t.columns and 'true_label' in df_t.columns:
                        break
                except:
                    continue
            if df_t is not None and 'text' in df_t.columns:
                break

        if df_t is None or 'text' not in df_t.columns:
            print(f"  ! {tf}: не удалось прочитать")
            continue

        df_t = df_t.dropna(subset=['text', 'true_label'])
        df_t['true_label'] = df_t['true_label'].astype(str).str.strip().str.lower()
        df_t = df_t[df_t['true_label'].isin(valid)]

        if len(df_t) == 0:
            print(f"  ! {tf}: нет записей после очистки")
            continue

        X_t = vectorizer.transform(df_t['text'].astype(str))
        y_true_t = df_t['true_label']
        y_pred_t = model.predict(X_t)

        acc_t = accuracy_score(y_true_t, y_pred_t)
        f1_t = f1_score(y_true_t, y_pred_t, average='macro')

        print(f"\n  ✅ Файл: {tf} ({len(df_t)} записей)")
        print(f"  >>> Accuracy на МУИВ: {acc_t:.4f}")
        print(f"  >>> F1-macro на МУИВ: {f1_t:.4f}")
        print("\n  Classification Report на целевом домене:")
        print(classification_report(y_true_t, y_pred_t))

        target_loaded = True
        break

    except Exception as e:
        print(f"  ! {tf}: {e}")
        continue

if not target_loaded:
    print("\n  ⚠️ Не удалось загрузить целевой домен.")