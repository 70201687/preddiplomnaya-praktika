"""
Точка входа в интеллектуальный сервис анализа тональности сообщений.

Запускает приложение для работы с моделью, а также отдельные этапы
пайплайна: загрузку данных, обучение, выбор модели, оценку, самопроверку.

Запуск без аргументов открывает веб-приложение для работы с моделью.

Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

import argparse
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_PATH = os.path.join(BASE_DIR, "app", "streamlit_app.py")

AUTHOR = "Пастухова Елизавета Владимировна"
TOPIC = "Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях"


def run_module(module_name):
    """Запускает модуль проекта как python -m и возвращает код завершения."""
    print(f"Запуск модуля: {module_name}")
    completed = subprocess.run([sys.executable, "-m", module_name], cwd=BASE_DIR)
    return completed.returncode


def run_app(port=8501):
    """Запускает веб-приложение для работы с обученной моделью."""
    if not os.path.exists(APP_PATH):
        print(f"Файл приложения не найден: {APP_PATH}")
        return 1
    print(f"Автор: {AUTHOR}")
    print(f"Тема ВКР: {TOPIC}")
    print(f"Запуск приложения: http://localhost:{port}")
    completed = subprocess.run(
        [sys.executable, "-m", "streamlit", "run", APP_PATH,
         "--server.port", str(port)],
        cwd=BASE_DIR,
    )
    return completed.returncode


def build_parser():
    """Формирует разбор аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Интеллектуальный сервис анализа тональности сообщений",
        epilog=f"Автор: {AUTHOR}",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="app",
        choices=["app", "data", "train", "select", "evaluate", "selfcheck"],
        help=(
            "app - приложение для работы с моделью (по умолчанию); "
            "data - загрузка и аудит данных; "
            "train - обучение модели; "
            "select - сравнение и выбор итоговой модели; "
            "evaluate - применение модели к контрольным примерам; "
            "selfcheck - самопроверка проекта"
        ),
    )
    parser.add_argument("--port", type=int, default=8501, help="порт веб-приложения")
    return parser


def main():
    """Главная функция точки входа."""
    args = build_parser().parse_args()

    if args.command == "app":
        return run_app(args.port)

    modules = {
        "data": "src.data_loader",
        "train": "src.train",
        "select": "src.model_selection",
        "evaluate": "src.evaluate",
        "selfcheck": "src.selfcheck",
    }
    return run_module(modules[args.command])


if __name__ == "__main__":
    sys.exit(main())