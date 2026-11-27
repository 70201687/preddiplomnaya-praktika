"""
Модуль самопроверки проекта.

Проверяет готовность проекта по требованиям к интеллектуальному сервису:
наличие обязательных файлов, сохранённых моделей и данных обучения,
достигнутый уровень точности, объём кода, число коммитов,
работоспособность модулей и применения модели.

Результат выводится в консоль и сохраняется в каталог reports.

Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

import ast
import importlib
import json
import os
import subprocess
import sys

from src.config import BASE_DIR, DATA_DIR, MODELS_DIR, REPORTS_DIR, DATASET_PATH


REQUIRED_FILES = [
    "main.py",
    "requirements.txt",
    "README.md",
    ".gitignore",
    "src/config.py",
    "src/data_loader.py",
    "src/preprocessing.py",
    "src/vectorization.py",
    "src/model.py",
    "src/train.py",
    "src/evaluate.py",
    "app/streamlit_app.py",
]

CODE_DIRS = ["src", "app"]
TARGET_ACCURACY = 0.70
TARGET_LOC = 2000
TARGET_COMMITS = 50

results = []


def record(name, ok, detail):
    """Регистрирует результат проверки."""
    results.append((name, ok, detail))
    mark = "ВЫПОЛНЕНО" if ok else "ТРЕБУЕТ ДОРАБОТКИ"
    print(f"[{mark}] {name}: {detail}")


def count_code_lines(path):
    """
    Считает общее число строк и число логических строк кода.
    Логическими считаются непустые строки, не являющиеся комментариями
    и не входящие в документирующие строковые литералы.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        source = handle.read()

    lines = source.splitlines()
    code_lines = set()
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            code_lines.add(number)

    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                body = getattr(node, "body", [])
                if (body and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)):
                    docstring = body[0]
                    for number in range(docstring.lineno, (docstring.end_lineno or docstring.lineno) + 1):
                        code_lines.discard(number)
    except SyntaxError:
        pass

    return len(lines), len(code_lines)


def git_output(args):
    """Выполняет команду git и возвращает её вывод."""
    try:
        completed = subprocess.run(
            ["git"] + args, cwd=BASE_DIR, capture_output=True, text=True, timeout=30
        )
        if completed.returncode != 0:
            return None
        return completed.stdout.strip()
    except Exception:
        return None


def check_files():
    """Проверяет наличие обязательных файлов проекта."""
    print("\n" + "=" * 78)
    print("1. ОБЯЗАТЕЛЬНЫЕ ФАЙЛЫ")
    print("=" * 78)
    for relative in REQUIRED_FILES:
        path = os.path.join(BASE_DIR, relative)
        exists = os.path.exists(path)
        record(relative, exists, "найден" if exists else "отсутствует")


def check_models():
    """Проверяет сохранённые модели и достигнутую точность."""
    print("\n" + "=" * 78)
    print("2. МОДЕЛИ И ТОЧНОСТЬ")
    print("=" * 78)

    versions = []
    if os.path.isdir(MODELS_DIR):
        for name in os.listdir(MODELS_DIR):
            if name.startswith("model") and name.endswith(".pkl"):
                digits = name[5:-4]
                if digits.isdigit():
                    versions.append(int(digits))
    versions.sort()

    record("Число сохранённых моделей", len(versions) >= 2,
           f"найдено {len(versions)}, требуется не менее двух")

    best_accuracy = 0.0
    for version in versions:
        model_path = os.path.join(MODELS_DIR, f"model{version}.pkl")
        vectorizer_path = os.path.join(MODELS_DIR, f"vectorizer_v{version}.pkl")
        meta_path = os.path.join(MODELS_DIR, f"model{version}_meta.json")

        has_vectorizer = os.path.exists(vectorizer_path)
        record(f"model{version}: векторизатор", has_vectorizer,
               "найден" if has_vectorizer else "отсутствует")

        accuracy = None
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
            accuracy = meta.get("accuracy")
            if accuracy is not None:
                best_accuracy = max(best_accuracy, float(accuracy))
            record(f"model{version}: метаданные", True,
                   f"алгоритм {meta.get('algorithm')}, Accuracy {accuracy}, "
                   f"F1-macro {meta.get('f1_macro')}")
        else:
            record(f"model{version}: метаданные", False, "файл метаданных отсутствует")

        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        record(f"model{version}: файл модели", size_mb > 0.01, f"{size_mb:.2f} МБ")

    record("Целевой уровень Accuracy", best_accuracy >= TARGET_ACCURACY,
           f"лучшая точность {best_accuracy:.4f}, требуется не менее {TARGET_ACCURACY:.2f}")


def check_data():
    """Проверяет наличие данных обучения."""
    print("\n" + "=" * 78)
    print("3. ДАННЫЕ ОБУЧЕНИЯ")
    print("=" * 78)
    exists = os.path.exists(DATASET_PATH)
    if exists:
        size_mb = os.path.getsize(DATASET_PATH) / (1024 * 1024)
        record("Файл датасета", size_mb > 1.0, f"{DATASET_PATH}, {size_mb:.1f} МБ")
    else:
        record("Файл датасета", False, "отсутствует, выполните python -m src.data_loader")

    ignored = git_output(["check-ignore", "-v", "data/rureviews.csv"])
    record("Данные не исключены из репозитория", ignored is None,
           "готовы к коммиту" if ignored is None else f"игнорируются правилом: {ignored}")

    ignored_models = git_output(["check-ignore", "-v", "models/model1.pkl"])
    record("Модели не исключены из репозитория", ignored_models is None,
           "готовы к коммиту" if ignored_models is None else f"игнорируются правилом: {ignored_models}")


def check_code_volume():
    """Считает объём кода в логических строках."""
    print("\n" + "=" * 78)
    print("4. ОБЪЁМ КОДА")
    print("=" * 78)

    total_lines = 0
    total_code = 0
    files = []

    for directory in CODE_DIRS:
        full = os.path.join(BASE_DIR, directory)
        if not os.path.isdir(full):
            continue
        for name in sorted(os.listdir(full)):
            if name.endswith(".py"):
                files.append(os.path.join(full, name))

    root_main = os.path.join(BASE_DIR, "main.py")
    if os.path.exists(root_main):
        files.append(root_main)

    for path in files:
        lines, code = count_code_lines(path)
        total_lines += lines
        total_code += code
        relative = os.path.relpath(path, BASE_DIR)
        print(f"  {relative:<40} всего {lines:>5}, кода {code:>5}")

    record("Логические строки кода", total_code >= TARGET_LOC,
           f"{total_code} из требуемых {TARGET_LOC} (всего строк {total_lines})")


def check_commits():
    """Проверяет число коммитов в репозитории."""
    print("\n" + "=" * 78)
    print("5. ИСТОРИЯ РЕПОЗИТОРИЯ")
    print("=" * 78)

    count = git_output(["rev-list", "--count", "HEAD"])
    if count is None:
        record("Число коммитов", False, "репозиторий git не инициализирован или нет коммитов")
        return
    number = int(count)
    record("Число коммитов", number >= TARGET_COMMITS,
           f"{number} из требуемых {TARGET_COMMITS}")

    branch = git_output(["rev-parse", "--abbrev-ref", "HEAD"])
    print(f"  Текущая ветка: {branch}")

    dirty = git_output(["status", "--porcelain"])
    record("Незакоммиченные изменения", not dirty,
           "рабочая копия чистая" if not dirty else "есть несохранённые изменения, сделайте коммит")


def check_notebook():
    """Проверяет наличие файла ноутбука."""
    print("\n" + "=" * 78)
    print("6. ФАЙЛ НОУТБУКА")
    print("=" * 78)
    found = []
    for root, dirs, names in os.walk(BASE_DIR):
        dirs[:] = [d for d in dirs if d not in {".venv", "venv", ".git", "__pycache__", ".idea"}]
        for name in names:
            if name.endswith(".ipynb"):
                found.append(os.path.relpath(os.path.join(root, name), BASE_DIR))
    record("Файл .ipynb", bool(found),
           ", ".join(found) if found else "отсутствует, требуется загрузить ноутбук с кодом")


def check_author_header():
    """Проверяет указание автора и темы в файле модели."""
    print("\n" + "=" * 78)
    print("7. ОФОРМЛЕНИЕ ФАЙЛА МОДЕЛИ")
    print("=" * 78)
    path = os.path.join(BASE_DIR, "src", "model.py")
    if not os.path.exists(path):
        record("Файл src/model.py", False, "отсутствует")
        return
    with open(path, "r", encoding="utf-8") as handle:
        head = handle.read(2000)
    record("Указан автор", "Пастухова" in head, "ФИО найдено в начале файла" if "Пастухова" in head else "ФИО не найдено")
    record("Указана тема работы", "тональности" in head,
           "тема найдена" if "тональности" in head else "тема не найдена")


def check_requirements():
    """Проверяет состав файла зависимостей."""
    print("\n" + "=" * 78)
    print("8. ЗАВИСИМОСТИ")
    print("=" * 78)
    path = os.path.join(BASE_DIR, "requirements.txt")
    if not os.path.exists(path):
        record("requirements.txt", False, "отсутствует")
        return
    with open(path, "r", encoding="utf-8") as handle:
        content = handle.read().lower()
    for library in ["pandas", "numpy", "scikit-learn", "streamlit", "matplotlib", "requests", "joblib"]:
        record(f"Зависимость {library}", library in content,
               "указана" if library in content else "не указана")
    record("Лишняя зависимость tensorflow", "tensorflow" not in content,
           "отсутствует, что соответствует используемым библиотекам"
           if "tensorflow" not in content else "указана, но в коде не используется, удалите")


def check_modules():
    """Проверяет синтаксис и импортируемость модулей."""
    print("\n" + "=" * 78)
    print("9. РАБОТОСПОСОБНОСТЬ МОДУЛЕЙ")
    print("=" * 78)

    for name in ["src.config", "src.data_loader", "src.preprocessing",
                 "src.vectorization", "src.model", "src.evaluate"]:
        try:
            importlib.import_module(name)
            record(f"Импорт {name}", True, "успешно")
        except Exception as exc:
            record(f"Импорт {name}", False, f"{type(exc).__name__}: {exc}")

    path = os.path.join(BASE_DIR, "app", "streamlit_app.py")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                ast.parse(handle.read())
            record("Синтаксис app/streamlit_app.py", True, "разбор без ошибок")
        except SyntaxError as exc:
            record("Синтаксис app/streamlit_app.py", False, f"строка {exc.lineno}: {exc.msg}")


def check_prediction():
    """Проверяет применение обученной модели по назначению."""
    print("\n" + "=" * 78)
    print("10. ПРИМЕНЕНИЕ МОДЕЛИ")
    print("=" * 78)
    try:
        from src.evaluate import load_trained_model, predict_batch

        versions = sorted(
            int(name[5:-4]) for name in os.listdir(MODELS_DIR)
            if name.startswith("model") and name.endswith(".pkl") and name[5:-4].isdigit()
        )
        if not versions:
            record("Применение модели", False, "нет сохранённых моделей")
            return

        model, vectorizer, meta = load_trained_model(versions[-1])
        examples = [
            "Преподаватели внимательные, всё понятно объясняют",
            "Столовые ужасные, еда холодная",
            "Сессия начинается с десятого января",
        ]
        predictions = predict_batch(model, vectorizer, examples, meta)
        record("Применение модели", len(predictions) == 3, "предсказания получены")
        for item in predictions:
            print(f"  {item['label']:<9} {item['confidence']:.3f}  {item['text']}")
    except Exception as exc:
        record("Применение модели", False, f"{type(exc).__name__}: {exc}")

def check_main_entry():
    """Проверяет, что main.py запускает приложение для работы с моделью."""
    print("\n" + "=" * 78)
    print("12. ТОЧКА ВХОДА ПРИЛОЖЕНИЯ")
    print("=" * 78)
    path = os.path.join(BASE_DIR, "main.py")
    if not os.path.exists(path):
        record("main.py", False, "файл отсутствует")
        return
    with open(path, "r", encoding="utf-8") as handle:
        content = handle.read()
    launches_app = "streamlit" in content and "streamlit_app.py" in content
    record("main.py запускает приложение", launches_app,
           "запуск приложения реализован" if launches_app
           else "main.py не запускает приложение для работы с моделью")
    has_choices = "argparse" in content
    record("main.py поддерживает этапы пайплайна", has_choices,
           "разбор команд реализован" if has_choices else "команды не предусмотрены")


def check_notebook_executed():
    """Проверяет, что ноутбук содержит результаты выполнения ячеек."""
    print("\n" + "=" * 78)
    print("13. ВЫПОЛНЕНИЕ НОУТБУКА")
    print("=" * 78)
    found = []
    for root, dirs, names in os.walk(BASE_DIR):
        dirs[:] = [d for d in dirs if d not in {".venv", "venv", ".git", "__pycache__", ".idea"}]
        for name in names:
            if name.endswith(".ipynb"):
                found.append(os.path.join(root, name))

    if not found:
        record("Выполненный ноутбук", False, "файл .ipynb не найден")
        return

    for path in found:
        relative = os.path.relpath(path, BASE_DIR)
        try:
            with open(path, "r", encoding="utf-8") as handle:
                notebook = json.load(handle)
        except Exception as exc:
            record(f"Чтение {relative}", False, f"{type(exc).__name__}: {exc}")
            continue

        cells = notebook.get("cells", [])
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        executed = [c for c in code_cells if c.get("outputs")]
        ok = bool(code_cells) and len(executed) >= max(1, int(len(code_cells) * 0.8))
        record(f"Результаты в {relative}", ok,
               f"выполнено {len(executed)} из {len(code_cells)} ячеек кода"
               if ok else
               f"выполнено {len(executed)} из {len(code_cells)} ячеек, требуется выполнить ноутбук")

def check_reports():
    """Проверяет наличие артефактов для отчёта."""
    print("\n" + "=" * 78)
    print("11. АРТЕФАКТЫ ДЛЯ ОТЧЁТА")
    print("=" * 78)
    expected = [
        "classification_report_v1.txt",
        "classification_report_v2.txt",
        "confusion_matrix_v1.csv",
        "confusion_matrix_v2.csv",
        "algorithm_comparison.csv",
        "improvement_summary.txt",
    ]
    for name in expected:
        path = os.path.join(REPORTS_DIR, name)
        exists = os.path.exists(path)
        record(name, exists, "найден" if exists else "отсутствует")


def main():
    """Запускает полную самопроверку проекта."""
    print("=" * 78)
    print("САМОПРОВЕРКА ПРОЕКТА")
    print("Пастухова Елизавета Владимировна")
    print("Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях")
    print("=" * 78)

    check_files()
    check_models()
    check_data()
    check_code_volume()
    check_commits()
    check_notebook()
    check_author_header()
    check_requirements()
    check_modules()
    check_prediction()
    check_main_entry()
    check_notebook_executed()
    check_reports()

    done = sum(1 for _, ok, _ in results if ok)
    pending = [(name, detail) for name, ok, detail in results if not ok]

    print("\n" + "=" * 78)
    print("ИТОГ")
    print("=" * 78)
    print(f"Проверок выполнено: {done} из {len(results)}")

    if pending:
        print("\nТребует доработки:")
        for name, detail in pending:
            print(f"  - {name}: {detail}")
    else:
        print("Все проверки пройдены.")

    path = os.path.join(REPORTS_DIR, "selfcheck.txt")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("САМОПРОВЕРКА ПРОЕКТА\n")
        handle.write("Пастухова Елизавета Владимировна\n\n")
        for name, ok, detail in results:
            handle.write(f"[{'ВЫПОЛНЕНО' if ok else 'ДОРАБОТКА'}] {name}: {detail}\n")
        handle.write(f"\nВыполнено {done} из {len(results)}\n")
        if pending:
            handle.write("\nТребует доработки:\n")
            for name, detail in pending:
                handle.write(f"  - {name}: {detail}\n")
    print(f"\nОтчёт сохранён: {path}")


if __name__ == "__main__":
    main()