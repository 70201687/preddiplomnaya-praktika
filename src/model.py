"""
Модуль построения нейронной сети.
Архитектура: многослойный перцептрон (MLP) на признаках TF-IDF.

Математическое описание:
    h1 = ReLU(W1 * x + b1)
    h2 = ReLU(W2 * h1 + b2)
    y  = softmax(W3 * h2 + b3)
где x - вектор TF-IDF признаков, W - матрицы весов, b - векторы смещений.
Функция потерь - категориальная кросс-энтропия с L2-регуляризацией весов.
Оптимизатор - Adam.

Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

from sklearn.neural_network import MLPClassifier


def build_model():
    """
    Строит нейронную сеть для трёхклассовой классификации тональности.

    Топология:
        входной слой   - размерность равна числу признаков TF-IDF
        скрытый слой 1 - 128 нейронов, активация ReLU
        скрытый слой 2 - 64 нейрона, активация ReLU
        выходной слой  - 3 нейрона, активация softmax

    :return: экземпляр MLPClassifier
    """
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=60,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        tol=1e-4,
        random_state=42,
        verbose=True,
    )
    return model