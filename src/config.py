"""
Модуль конфигурации проекта.
Хранит пути, параметры датасета и гиперпараметры модели.
Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR):
    os.makedirs(_d, exist_ok=True)

# Основной источник: RuReviews (Smetanin, Komarov, 2019)
# Официальный репозиторий: https://github.com/sismetanin/rureviews
DATASET_URLS = [
    "https://raw.githubusercontent.com/sismetanin/rureviews/master/women-clothing-accessories.3-class.balanced.csv",
    "https://raw.githubusercontent.com/searayeah/russian-sentiment-emotion-datasets/main/RuReviews/women-clothing-accessories.3-class.balanced.csv",
]

DATASET_PATH = os.path.join(DATA_DIR, "rureviews.csv")
DATASET_NAME = "RuReviews (women clothing and accessories, 3-class balanced)"

NUM_CLASSES = 3

ID_TO_LABEL = {
    0: "negative",
    1: "neutral",
    2: "positive"
}

LABEL_TO_ID = {v: k for k, v in ID_TO_LABEL.items()}

# Параметры векторизации
MAX_FEATURES = 15000
NGRAM_RANGE = (1, 2)

# Версия сохраняемой модели (для сравнения model1 / model2)
MODEL_VERSION = 1