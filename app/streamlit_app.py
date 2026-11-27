"""
Веб-интерфейс интеллектуального сервиса анализа тональности сообщений
в социальных сетях.

Реализует операции, требуемые методическими указаниями для интеллектуального
сервиса: загрузка и сохранение данных, обучение модели, сохранение и загрузка
модели, применение модели по назначению, сравнение нескольких вариантов моделей,
проверка качества на вручную размеченной выборке реальных сообщений.

История предсказаний и выборка валидации хранятся в базе данных SQLite.

Автор: Пастухова Елизавета Владимировна
Тема ВКР: Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях
"""

import contextlib
import inspect
import io
import json
import os
import sqlite3
import sys
import textwrap
from contextlib import closing
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    DATA_DIR, MODELS_DIR, REPORTS_DIR, ID_TO_LABEL,
    DATASET_URLS, DATASET_NAME, MAX_FEATURES,
)
from src.data_loader import load_dataset, download_dataset
from src.preprocessing import prepare_corpus
from src.vectorization import build_vectorizer, texts_to_features
from src.evaluate import load_trained_model, predict_batch


AUTHOR = "Пастухова Елизавета Владимировна"
TOPIC = "Интеллектуальный анализ и прогноз тональности сообщений в социальных сетях"
ORGANIZATION = "ЧОУВО «Московский университет имени С.Ю. Витте»"

LABEL_RU = {"negative": "Негативная", "neutral": "Нейтральная", "positive": "Позитивная"}
LABEL_ORDER = ["negative", "neutral", "positive"]
LABEL_TO_ID_LOCAL = {"negative": 0, "neutral": 1, "positive": 2}

PALETTE = {
    "ink": "#150C2E", "surface": "#261758", "surface2": "#2F1D6B",
    "line": "#4B2E8F", "text": "#F5EFFF", "muted": "#B7A9DE",
    "negative": "#FF3B5C", "neutral": "#FFB020", "positive": "#22E39A",
    "info": "#3DA9FF", "violet": "#A855F7", "magenta": "#FF4FD8", "teal": "#14D3C4",
}

CHART_HUES = [
    PALETTE["violet"], PALETTE["info"], PALETTE["teal"], PALETTE["magenta"],
    PALETTE["neutral"], PALETTE["positive"], PALETTE["negative"], "#8FA0FF",
]

CMAP_DARK = LinearSegmentedColormap.from_list(
    "sentiment_dark", ["#1E1145", "#4B2E8F", "#A855F7", "#14D3C4"]
)

DEMO_MESSAGES = [
    "Преподаватели внимательные, всё понятно объясняют, учиться нравится",
    "Столовые в новом корпусе ужасные, еда холодная и очередь огромная",
    "Пары отменили, пойду гулять",
    "Защитила курсовую на отлично, спасибо научному руководителю",
    "Расписание опять поменяли, никто ничего не успевает планировать",
    "Пришла справка из деканата, документы приняли с первого раза",
    "Общежитие в плохом состоянии, ремонт никто не делает",
    "Библиотека работает до восьми, удобно готовиться к сессии",
    "Оплата прошла через личный кабинет, квитанция пришла на почту",
    "Дистанционная платформа зависает во время вебинаров, это мешает",
]

# Шаблоны сообщений об университете для ручной разметки.
# Это заготовки: их следует заменить реально собранными сообщениями
# с указанием источника, как того требует задание руководителя.
VALIDATION_TEMPLATES = [
    ("Поступила на заочное, куратор помог разобраться с документами, очень довольна", "positive"),
    ("Три недели не могут починить проектор в аудитории, пары срываются", "negative"),
    ("Сессия начинается с десятого января, расписание выложили на сайте", "neutral"),
    ("Преподаватель по статистике объясняет лучше всех, наконец поняла тему", "positive"),
    ("Столовая закрыта на ремонт, поесть негде, это неудобно", "negative"),
    ("Справка об обучении готова, забрала в деканате", "neutral"),
    ("Платформа для вебинаров работает без сбоев, удобно смотреть записи", "positive"),
    ("Оплатил семестр, но платёж не отразился в личном кабинете, поддержка молчит", "negative"),
    ("Библиотека продлила часы работы на период сессии", "neutral"),
    ("Научный руководитель помогает с подбором литературы, спасибо ему", "positive"),
    ("В общежитии холодные батареи, сидим в куртках", "negative"),
    ("Пришло уведомление о переносе консультации на пятницу", "neutral"),
    ("Кампус благоустроили, зоны для отдыха сделали, приятно находиться", "positive"),
    ("Зачётку не выдают второй месяц, из-за этого проблемы со стипендией", "negative"),
    ("Аудитория перенесена в другой корпус, кабинет указан в расписании", "neutral"),
    ("Куратор быстро отвечает на вопросы, помог оформить академотпуск", "positive"),
    ("Wi-Fi в корпусе постоянно отваливается, работать невозможно", "negative"),
    ("Опубликован список тем курсовых работ на кафедре", "neutral"),
    ("Защитила диплом на отлично, комиссия отметила практическую часть", "positive"),
    ("Стипендия пришла с задержкой на две недели", "negative"),
    ("Приём документов на магистратуру открыт до августа", "neutral"),
    ("Практика в компании организована университетом, получила реальный опыт", "positive"),
    ("Расписание составлено неудобно, между парами по три часа окна", "negative"),
    ("Электронная ведомость обновлена, оценки выставлены", "neutral"),
]

SAVED_VIEWS = {
    "Все сообщения": {"classes": LABEL_ORDER, "mismatch": False, "query": "", "sort": "Сначала новые"},
    "Только ошибки модели": {"classes": LABEL_ORDER, "mismatch": True, "query": "", "sort": "Уверенность по убыванию"},
    "Негативные жалобы": {"classes": ["negative"], "mismatch": False, "query": "", "sort": "Сначала новые"},
    "Требуют проверки": {"classes": LABEL_ORDER, "mismatch": False, "query": "", "sort": "Уверенность по возрастанию"},
}

st.set_page_config(
    page_title="Анализ тональности сообщений",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Совместимость версий Streamlit
# ---------------------------------------------------------------------------

_WIDTH_SUPPORT = {}


def stretch(widget):
    """
    Возвращает параметры растягивания элемента по ширине контейнера.
    В новых версиях Streamlit используется параметр width,
    в прежних версиях - use_container_width.
    """
    name = getattr(widget, "__name__", str(widget))
    if name not in _WIDTH_SUPPORT:
        try:
            _WIDTH_SUPPORT[name] = "width" in inspect.signature(widget).parameters
        except (TypeError, ValueError):
            _WIDTH_SUPPORT[name] = False
    if _WIDTH_SUPPORT[name]:
        return {"width": "stretch"}
    return {"use_container_width": True}


# ---------------------------------------------------------------------------
# Оформление
# ---------------------------------------------------------------------------

def html(block):
    """
    Выводит HTML-разметку.
    Отступы снимаются обязательно: строки с четырьмя пробелами трактуются
    разметчиком как блок кода и выводятся как текст вместо оформления.
    """
    st.markdown(textwrap.dedent(block).strip(), unsafe_allow_html=True)


def inject_styles():
    """Внедряет единую визуальную систему интерфейса."""
    p = PALETTE
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;800&family=JetBrains+Mono:wght@500&display=swap');

html, body, [class*="css"] {{ font-family: 'Manrope', system-ui, sans-serif; }}

[data-testid="stAppViewContainer"] {{
    background:
        radial-gradient(1100px 620px at 8% -8%, rgba(168,85,247,.30), transparent 60%),
        radial-gradient(900px 520px at 96% 4%, rgba(61,169,255,.20), transparent 62%),
        radial-gradient(760px 520px at 50% 108%, rgba(255,79,216,.16), transparent 60%),
        linear-gradient(168deg, {p['ink']} 0%, #1A1039 46%, #120A28 100%);
    background-attachment: fixed;
}}
[data-testid="stAppViewContainer"]::before {{
    content: ""; position: fixed; inset: 0; pointer-events: none; opacity: .05;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='3'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)'/%3E%3C/svg%3E");
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #1C1140 0%, #241553 60%, #1A0F3C 100%);
    border-right: 1px solid {p['line']};
}}
[data-testid="stSidebar"] * {{ color: {p['text']}; }}

h1, h2, h3, h4 {{ color: {p['text']}; letter-spacing: -.02em; }}
h1 {{ font-weight: 800; }}
p, li, label, span {{ color: {p['text']}; }}
[data-testid="stCaptionContainer"] {{ color: {p['muted']}; }}

.hero {{
    position: relative; overflow: hidden;
    border: 1px solid {p['line']}; border-radius: 22px;
    padding: 30px 32px; margin-bottom: 22px;
    background:
        radial-gradient(700px 300px at 12% 0%, rgba(255,79,216,.24), transparent 62%),
        radial-gradient(620px 300px at 88% 100%, rgba(20,211,196,.20), transparent 60%),
        linear-gradient(120deg, #2B1A63 0%, #3A2181 48%, #241553 100%);
    box-shadow: 0 26px 60px -30px rgba(0,0,0,.85);
}}
.hero::after {{
    content: ""; position: absolute; right: -90px; top: -90px;
    width: 300px; height: 300px; border-radius: 50%;
    background: conic-gradient(from 0deg, {p['violet']}, {p['info']}, {p['teal']}, {p['magenta']}, {p['violet']});
    filter: blur(58px); opacity: .40;
}}
.hero-eyebrow {{
    display: inline-flex; align-items: center; gap: 9px;
    font-size: 12px; font-weight: 700; letter-spacing: .16em;
    text-transform: uppercase; color: {p['teal']};
    padding: 7px 14px; border-radius: 999px;
    border: 1px solid rgba(20,211,196,.42); background: rgba(20,211,196,.10);
}}
.hero h1 {{ margin: 16px 0 8px; font-size: 38px; line-height: 1.10; }}
.hero p {{ color: #D9CEFA; max-width: 820px; margin: 0; font-size: 15px; }}
.hero-meta {{ margin-top: 18px; display: flex; flex-wrap: wrap; gap: 10px; }}
.hero-meta span {{
    font-size: 12.5px; padding: 7px 13px; border-radius: 10px;
    background: rgba(255,255,255,.07); border: 1px solid {p['line']}; color: #E6DDFF;
}}

.kpi {{
    border: 1px solid {p['line']}; border-radius: 18px; padding: 18px 20px;
    background: linear-gradient(160deg, rgba(47,29,107,.92), rgba(30,17,69,.92));
    box-shadow: inset 0 1px 0 rgba(255,255,255,.06); height: 100%;
}}
.kpi-label {{ font-size: 11.5px; letter-spacing: .13em; text-transform: uppercase; color: {p['muted']}; font-weight: 700; }}
.kpi-value {{ font-family: 'JetBrains Mono', monospace; font-size: 31px; font-weight: 500; margin-top: 8px; line-height: 1; }}
.kpi-note {{ font-size: 12.5px; color: {p['muted']}; margin-top: 8px; }}
.kpi-bar {{ height: 4px; border-radius: 4px; margin-top: 14px; }}

.panel {{
    border: 1px solid {p['line']}; border-radius: 18px; padding: 20px;
    background: linear-gradient(170deg, rgba(38,23,88,.94), rgba(24,14,56,.94));
}}
.panel-sticky {{ position: sticky; top: 12px; }}
.panel-title {{ font-size: 12px; letter-spacing: .14em; text-transform: uppercase; color: {p['teal']}; font-weight: 800; margin-bottom: 6px; }}

.chip {{ display: inline-flex; align-items: center; gap: 8px; padding: 6px 13px; border-radius: 999px; font-size: 12.5px; font-weight: 700; white-space: nowrap; }}
.chip-dot {{ width: 8px; height: 8px; border-radius: 50%; }}

.msg-card {{
    border: 1px solid {p['line']}; border-left-width: 4px;
    border-radius: 14px; padding: 15px 17px; margin-bottom: 11px;
    background: linear-gradient(120deg, rgba(43,26,99,.86), rgba(28,17,66,.86));
    transition: transform .16s ease, box-shadow .16s ease;
}}
.msg-card:hover {{ transform: translateY(-2px); box-shadow: 0 16px 34px -22px rgba(0,0,0,.9); }}
.msg-text {{ font-size: 14.5px; line-height: 1.5; color: #EFE7FF; word-break: break-word; }}
.msg-head {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 10px; flex-wrap: wrap; }}
.msg-conf {{ font-family: 'JetBrains Mono', monospace; font-size: 13px; color: {p['muted']}; }}
.msg-src {{ font-size: 11.5px; color: {p['muted']}; margin-top: 9px; word-break: break-all; }}

.prob-row {{ display: flex; align-items: center; gap: 10px; margin-top: 7px; }}
.prob-name {{ width: 96px; font-size: 11.5px; color: {p['muted']}; }}
.prob-track {{ flex: 1; height: 7px; border-radius: 6px; background: rgba(255,255,255,.09); overflow: hidden; }}
.prob-fill {{ height: 100%; border-radius: 6px; }}
.prob-num {{ width: 54px; text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: #DCD1FA; }}

.flag {{ font-size: 11.5px; font-weight: 700; padding: 5px 11px; border-radius: 8px; color: {p['neutral']}; background: rgba(255,176,32,.13); border: 1px solid rgba(255,176,32,.40); }}
.ok-flag {{ font-size: 11.5px; font-weight: 700; padding: 5px 11px; border-radius: 8px; color: {p['positive']}; background: rgba(34,227,154,.13); border: 1px solid rgba(34,227,154,.40); }}
.bad-flag {{ font-size: 11.5px; font-weight: 700; padding: 5px 11px; border-radius: 8px; color: {p['negative']}; background: rgba(255,59,92,.13); border: 1px solid rgba(255,59,92,.40); }}

.stButton > button, .stDownloadButton > button {{
    border-radius: 12px; font-weight: 700;
    border: 1px solid rgba(168,85,247,.55);
    background: linear-gradient(120deg, {p['violet']} 0%, #7C3AED 52%, {p['info']} 100%);
    color: #FFFFFF; padding: 10px 18px;
    transition: transform .14s ease, box-shadow .14s ease, filter .14s ease;
    box-shadow: 0 12px 26px -16px rgba(124,58,237,.95);
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    transform: translateY(-2px); filter: brightness(1.10);
    box-shadow: 0 18px 34px -16px rgba(61,169,255,.85);
}}
.stButton > button:active, .stDownloadButton > button:active {{ transform: translateY(0); }}
.stButton > button:disabled {{ filter: grayscale(.6); opacity: .5; transform: none; }}

[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
[data-baseweb="select"] > div, [data-testid="stNumberInput"] input {{
    background: rgba(18,10,42,.86) !important;
    border: 1px solid {p['line']} !important;
    border-radius: 12px !important; color: {p['text']} !important;
}}
[data-testid="stTextArea"] textarea:focus, [data-testid="stTextInput"] input:focus {{
    border-color: {p['teal']} !important; box-shadow: 0 0 0 3px rgba(20,211,196,.18) !important;
}}
[data-baseweb="slider"] div[role="slider"] {{ background: {p['teal']}; border-color: {p['teal']}; box-shadow: 0 0 0 6px rgba(20,211,196,.16); }}
[data-testid="stTabs"] [role="tab"] {{ border-radius: 11px 11px 0 0; font-weight: 700; color: {p['muted']}; }}
[data-testid="stTabs"] [aria-selected="true"] {{ color: {p['text']}; background: rgba(168,85,247,.16); }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background: {p['magenta']}; }}
[data-testid="stDataFrame"], [data-testid="stTable"] {{ border: 1px solid {p['line']}; border-radius: 14px; overflow: hidden; }}
[data-testid="stAlert"] {{ border-radius: 14px; border: 1px solid {p['line']}; }}
[data-testid="stExpander"] {{ border: 1px solid {p['line']}; border-radius: 14px; background: rgba(30,17,69,.6); }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ border-radius: 12px; padding: 9px 12px; margin-bottom: 4px; border: 1px solid transparent; transition: all .15s ease; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(168,85,247,.14); border-color: {p['line']}; }}
[data-testid="stLatex"] {{ background: rgba(18,10,42,.6); border: 1px solid {p['line']}; border-radius: 12px; padding: 12px 14px; overflow-x: auto; }}

::-webkit-scrollbar {{ width: 11px; height: 11px; }}
::-webkit-scrollbar-track {{ background: #1A0F3C; }}
::-webkit-scrollbar-thumb {{ background: linear-gradient(180deg, {p['violet']}, {p['info']}); border-radius: 8px; border: 2px solid #1A0F3C; }}
::-webkit-scrollbar-thumb:hover {{ background: linear-gradient(180deg, {p['magenta']}, {p['teal']}); }}

.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1460px; }}
#MainMenu, footer {{ visibility: hidden; }}
</style>
        """,
        unsafe_allow_html=True,
    )


def hero(eyebrow, title, subtitle, tags=None):
    """Выводит заголовочный блок раздела."""
    tags_html = ""
    if tags:
        tags_html = '<div class="hero-meta">' + "".join(f"<span>{t}</span>" for t in tags) + "</div>"
    html(f"""
<div class="hero">
<div class="hero-eyebrow">{eyebrow}</div>
<h1>{title}</h1>
<p>{subtitle}</p>
{tags_html}
</div>
    """)


def kpi(label, value, note, color):
    """Выводит карточку показателя."""
    html(f"""
<div class="kpi">
<div class="kpi-label">{label}</div>
<div class="kpi-value" style="color:{color}">{value}</div>
<div class="kpi-note">{note}</div>
<div class="kpi-bar" style="background:linear-gradient(90deg,{color},transparent)"></div>
</div>
    """)


def chip(label, prefix=""):
    """Возвращает цветную метку класса тональности."""
    color = PALETTE.get(label, PALETTE["muted"])
    text = f"{prefix}{LABEL_RU.get(label, label)}"
    return (
        f'<span class="chip" style="color:{color};background:{color}1F;border:1px solid {color}66">'
        f'<span class="chip-dot" style="background:{color}"></span>{text}</span>'
    )


def prob_bars(probabilities):
    """Возвращает полосы вероятностей классов."""
    rows = []
    for key in LABEL_ORDER:
        value = float(probabilities.get(key, 0.0))
        color = PALETTE[key]
        rows.append(
            f'<div class="prob-row"><div class="prob-name">{LABEL_RU[key]}</div>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{value * 100:.1f}%;'
            f'background:linear-gradient(90deg,{color},{color}99)"></div></div>'
            f'<div class="prob-num">{value * 100:.1f}%</div></div>'
        )
    return "".join(rows)


def message_card(item, threshold, show_probs=True):
    """Выводит карточку результата анализа сообщения."""
    color = PALETTE[item["label"]]
    flag = '<span class="flag">Проверить вручную</span>' if item["confidence"] < threshold else ""
    bars = prob_bars(item["probabilities"]) if show_probs else ""
    html(f"""
<div class="msg-card" style="border-left-color:{color}">
<div class="msg-head">{chip(item['label'])}<span class="msg-conf">уверенность {item['confidence'] * 100:.2f}%</span>{flag}</div>
<div class="msg-text">{item['text']}</div>
{bars}
</div>
    """)


def validation_card(row, threshold, show_probs=True):
    """Выводит карточку сопоставления ручной разметки и предсказания модели."""
    matched = row["true_label"] == row["pred_label"]
    color = PALETTE["positive"] if matched else PALETTE["negative"]
    status = '<span class="ok-flag">Совпало</span>' if matched else '<span class="bad-flag">Ошибка модели</span>'
    low = '<span class="flag">Низкая уверенность</span>' if row["confidence"] < threshold else ""
    bars = prob_bars(row["probabilities"]) if show_probs else ""
    source = f'<div class="msg-src">Источник: {row["source"]}</div>' if row.get("source") else ""
    note = f'<div class="msg-src">Примечание: {row["note"]}</div>' if row.get("note") else ""
    html(f"""
<div class="msg-card" style="border-left-color:{color}">
<div class="msg-head">{chip(row['true_label'], 'Разметка: ')}{chip(row['pred_label'], 'Модель: ')}<span class="msg-conf">{row['confidence'] * 100:.2f}%</span>{status}{low}</div>
<div class="msg-text">{row['message']}</div>
{bars}
{source}
{note}
</div>
    """)


def panel_open(title, sticky=False):
    """Открывает оформленную панель."""
    cls = "panel panel-sticky" if sticky else "panel"
    html(f'<div class="{cls}"><div class="panel-title">{title}</div>')


def panel_close():
    """Закрывает оформленную панель."""
    html("</div>")


def style_axes(fig, ax):
    """Приводит график к визуальной системе интерфейса."""
    fig.patch.set_facecolor(PALETTE["surface"])
    ax.set_facecolor("#1E1145")
    for spine in ax.spines.values():
        spine.set_color(PALETTE["line"])
    ax.tick_params(colors=PALETTE["muted"], labelsize=9)
    ax.title.set_color(PALETTE["text"])
    ax.xaxis.label.set_color(PALETTE["muted"])
    ax.yaxis.label.set_color(PALETTE["muted"])
    ax.grid(axis="y", color=PALETTE["line"], alpha=0.35, linewidth=0.7)
    ax.set_axisbelow(True)


def legend_style(ax, **kwargs):
    """Оформляет легенду графика."""
    return ax.legend(facecolor=PALETTE["surface"], edgecolor=PALETTE["line"],
                     labelcolor=PALETTE["text"], fontsize=8.5, **kwargs)


def show_figure(fig, key):
    """Выводит график и кнопку его выгрузки для отчёта."""
    st.pyplot(fig, **stretch(st.pyplot))
    st.download_button("График для отчёта (PNG)", figure_bytes(fig),
                       f"{key}.png", "image/png", key=f"dl_{key}",
                       **stretch(st.download_button))
    plt.close(fig)


def figure_bytes(fig):
    """Возвращает изображение графика для выгрузки в отчёт."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=170, facecolor=fig.get_facecolor())
    buffer.seek(0)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# База данных
# ---------------------------------------------------------------------------

def db_connect():
    """
    Открывает соединение с базой данных.
    При наличии модуля src.database используется единая база сервиса,
    иначе создаётся автономное хранилище.
    Схема базы инициализируется отдельно и только один раз.
    """
    try:
        from src.database import get_connection
        with contextlib.redirect_stdout(io.StringIO()):
            return get_connection()
    except Exception:
        path = os.path.join(DATA_DIR, "service_history.db")
        conn = sqlite3.connect(path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn


def db_ready():
    """Создаёт таблицы истории предсказаний и выборки валидации."""
    with closing(db_connect()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                message TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                model_version INTEGER,
                flagged INTEGER DEFAULT 0,
                source TEXT DEFAULT 'manual'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS validation_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                position INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                message TEXT NOT NULL,
                true_label TEXT NOT NULL,
                source TEXT DEFAULT '',
                note TEXT DEFAULT '',
                origin TEXT DEFAULT 'manual'
            )
            """
        )
        conn.commit()


@st.cache_resource(show_spinner=False)
def ensure_database():
    """
    Однократная инициализация схемы базы данных за время работы сервера.
    Кэширование предотвращает повторное создание таблиц при каждом действии.
    """
    try:
        from src.database import init_db
        init_db()
    except Exception:
        pass
    db_ready()
    return True


def db_insert(rows):
    """Сохраняет результаты анализа в историю."""
    if not rows:
        return
    with closing(db_connect()) as conn:
        conn.executemany(
            "INSERT INTO prediction_history "
            "(created_at, message, label, confidence, model_version, flagged, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()


def db_fetch():
    """Читает историю предсказаний."""
    with closing(db_connect()) as conn:
        cursor = conn.execute(
            "SELECT id, created_at, message, label, confidence, model_version, flagged, source "
            "FROM prediction_history ORDER BY id DESC")
        return pd.DataFrame([dict(r) for r in cursor.fetchall()])


def db_delete(ids):
    """Удаляет выбранные записи истории."""
    if not ids:
        return
    with closing(db_connect()) as conn:
        conn.executemany("DELETE FROM prediction_history WHERE id = ?", [(int(i),) for i in ids])
        conn.commit()


def db_clear():
    """Полностью очищает историю предсказаний."""
    with closing(db_connect()) as conn:
        conn.execute("DELETE FROM prediction_history")
        conn.commit()


def val_fetch():
    """Читает выборку ручной разметки."""
    with closing(db_connect()) as conn:
        cursor = conn.execute(
            "SELECT id, position, created_at, message, true_label, source, note, origin "
            "FROM validation_samples ORDER BY position DESC, id DESC")
        return pd.DataFrame([dict(r) for r in cursor.fetchall()])


def val_add(message, true_label, source="", note="", origin="manual"):
    """Добавляет сообщение в выборку валидации."""
    with closing(db_connect()) as conn:
        cursor = conn.execute("SELECT COALESCE(MAX(position), 0) + 1 FROM validation_samples")
        position = int(cursor.fetchone()[0])
        conn.execute(
            "INSERT INTO validation_samples "
            "(position, created_at, message, true_label, source, note, origin) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (position, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             message, true_label, source, note, origin))
        conn.commit()


def val_update(sample_id, message, true_label, source, note):
    """Изменяет сообщение выборки валидации."""
    with closing(db_connect()) as conn:
        conn.execute(
            "UPDATE validation_samples SET message = ?, true_label = ?, source = ?, note = ? "
            "WHERE id = ?", (message, true_label, source, note, int(sample_id)))
        conn.commit()


def val_delete(ids):
    """Удаляет выбранные сообщения выборки."""
    if not ids:
        return
    with closing(db_connect()) as conn:
        conn.executemany("DELETE FROM validation_samples WHERE id = ?", [(int(i),) for i in ids])
        conn.commit()


def val_restore(rows):
    """Восстанавливает удалённые сообщения выборки."""
    if not rows:
        return
    with closing(db_connect()) as conn:
        conn.executemany(
            "INSERT INTO validation_samples "
            "(id, position, created_at, message, true_label, source, note, origin) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(int(r["id"]), int(r["position"]), r["created_at"], r["message"],
              r["true_label"], r["source"], r["note"], r["origin"]) for r in rows])
        conn.commit()


def val_move(sample_id, direction):
    """Перемещает сообщение в порядке выборки."""
    frame = val_fetch().sort_values("position")
    ids = frame["id"].tolist()
    if sample_id not in ids:
        return
    index = ids.index(sample_id)
    target = index + direction
    if target < 0 or target >= len(ids):
        return
    ids[index], ids[target] = ids[target], ids[index]
    with closing(db_connect()) as conn:
        for position, identifier in enumerate(ids, start=1):
            conn.execute("UPDATE validation_samples SET position = ? WHERE id = ?",
                         (position, int(identifier)))
        conn.commit()


def val_clear():
    """Очищает выборку валидации."""
    with closing(db_connect()) as conn:
        conn.execute("DELETE FROM validation_samples")
        conn.commit()


def val_seed():
    """Наполняет выборку шаблонами сообщений при первом запуске."""
    if st.session_state.get("val_seeded"):
        return
    st.session_state["val_seeded"] = True
    if not val_fetch().empty:
        return
    for message, label in VALIDATION_TEMPLATES:
        val_add(message, label, source="шаблон для замены",
                note="Замените реально собранным сообщением", origin="template")


# ---------------------------------------------------------------------------
# Данные и модели
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def get_dataset():
    """Загружает и кэширует размеченный корпус."""
    return load_dataset()


def available_versions():
    """Возвращает список сохранённых версий моделей."""
    if not os.path.isdir(MODELS_DIR):
        return []
    result = []
    for name in os.listdir(MODELS_DIR):
        if name.startswith("model") and name.endswith(".pkl"):
            digits = name[5:-4]
            if digits.isdigit():
                result.append(int(digits))
    return sorted(result)


def read_meta(version):
    """Читает метаданные модели."""
    path = os.path.join(MODELS_DIR, f"model{version}_meta.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_resource(show_spinner=False)
def get_model(version):
    """Загружает модель и векторизатор с кэшированием."""
    return load_trained_model(int(version))


def analyze(texts, version):
    """Применяет модель к списку сообщений."""
    model, vectorizer, meta = get_model(int(version))
    return predict_batch(model, vectorizer, texts, meta)


def seed_history():
    """Наполняет историю демонстрационными сообщениями при первом запуске."""
    if st.session_state.get("seeded"):
        return
    st.session_state["seeded"] = True
    versions = available_versions()
    if not versions or not db_fetch().empty:
        return
    version = versions[-1]
    try:
        results = analyze(DEMO_MESSAGES, version)
    except Exception:
        return
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db_insert([(now, r["text"], r["label"], round(r["confidence"], 4), int(version),
                int(r["confidence"] < 0.55), "demo") for r in results])


def export_frame(frame):
    """Формирует файл выгрузки в формате XLSX либо CSV."""
    try:
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            frame.to_excel(writer, index=False, sheet_name="Результаты")
        return buffer.getvalue(), "results.xlsx", (
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except Exception:
        return frame.to_csv(index=False).encode("utf-8-sig"), "results.csv", "text/csv"


def load_report(name):
    """Читает таблицу результатов эксперимента, если она существует."""
    path = os.path.join(REPORTS_DIR, name)
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# Разделы интерфейса
# ---------------------------------------------------------------------------

def page_overview():
    """Раздел обзора: состояние сервиса и сводная аналитика."""
    hero("Мониторинг репутации", "Анализ тональности сообщений",
         "Интеллектуальный сервис автоматизированной классификации русскоязычных "
         "сообщений социальных сетей для мониторинга репутации университета. "
         "Три класса тональности, оценка уверенности и направление неоднозначных "
         "сообщений на ручную проверку.",
         [ORGANIZATION, f"Автор: {AUTHOR}", "Классов тональности: 3"])

    versions = available_versions()
    history = db_fetch()
    validation = val_fetch()
    metas = [(v, read_meta(v)) for v in versions]
    scored = [(v, m) for v, m in metas if m.get("accuracy") is not None]
    best = max(scored, key=lambda item: item[1]["accuracy"]) if scored else (None, {})

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Сохранённых моделей", len(versions),
            "Каждая версия хранится с векторизатором и метаданными", PALETTE["violet"])
    with c2:
        acc = best[1].get("accuracy")
        kpi("Лучшая Accuracy", f"{acc * 100:.2f}%" if acc else "нет данных",
            f"Целевой уровень не ниже 70%, модель {best[0]}" if best[0] else "Обучите модель",
            PALETTE["positive"] if acc and acc >= 0.70 else PALETTE["neutral"])
    with c3:
        kpi("Записей в истории", len(history), "Сохраняются в базе данных SQLite", PALETTE["info"])
    with c4:
        real = int((validation["origin"] == "manual").sum()) if not validation.empty else 0
        kpi("Размечено вручную", real, f"Всего в выборке валидации: {len(validation)}", PALETTE["teal"])

    st.write("")
    left, right = st.columns([1.15, 1])

    with left:
        st.markdown("#### Распределение тональности в истории")
        if history.empty:
            st.info("История пуста. Перейдите в раздел анализа сообщений.")
        else:
            counts = history["label"].value_counts().reindex(LABEL_ORDER).fillna(0)
            fig, ax = plt.subplots(figsize=(7.2, 3.5))
            bars = ax.bar([LABEL_RU[k] for k in LABEL_ORDER], counts.values,
                          color=[PALETTE[k] for k in LABEL_ORDER], width=0.56)
            for bar, value in zip(bars, counts.values):
                ax.text(bar.get_x() + bar.get_width() / 2, value + max(counts.values) * 0.04,
                        f"{int(value)}", ha="center", color=PALETTE["text"],
                        fontsize=10, fontweight="bold")
            ax.set_ylabel("Количество сообщений")
            ax.set_title("Классы тональности распознанных сообщений")
            ax.set_ylim(0, max(counts.values) * 1.24 + 1)
            style_axes(fig, ax)
            fig.tight_layout()
            show_figure(fig, "history_distribution")

    with right:
        st.markdown("#### Качество сохранённых моделей")
        rows = [{"Версия": v, "Алгоритм": m.get("algorithm", "не указан"),
                 "Представление": m.get("representation", "wordforms"),
                 "Accuracy": m.get("accuracy"), "F1-macro": m.get("f1_macro")}
                for v, m in metas]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, **stretch(st.dataframe))
        if scored:
            fig, ax = plt.subplots(figsize=(6.4, 3.0))
            labels = [f"model{v}" for v, _ in scored]
            values = [m["accuracy"] for _, m in scored]
            colors = [CHART_HUES[i % len(CHART_HUES)] for i in range(len(values))]
            bars = ax.barh(labels, values, color=colors, height=0.5)
            ax.axvline(0.70, color=PALETTE["neutral"], linestyle="--",
                       linewidth=1.4, label="Целевой уровень 0.70")
            for bar, value in zip(bars, values):
                ax.text(min(value + 0.012, 0.94), bar.get_y() + bar.get_height() / 2,
                        f"{value:.4f}", va="center", color=PALETTE["text"], fontsize=9)
            ax.set_xlim(0, 1.0)
            ax.set_xlabel("Accuracy на тестовой выборке")
            ax.set_title("Сравнение версий по точности")
            style_axes(fig, ax)
            ax.grid(axis="x", color=PALETTE["line"], alpha=0.35)
            ax.grid(axis="y", alpha=0)
            legend_style(ax, loc="lower right")
            fig.tight_layout()
            show_figure(fig, "models_accuracy")
        elif not rows:
            st.warning("Сохранённые модели не найдены. Откройте раздел обучения.")


def page_analysis():
    """Основной раздел: применение модели по назначению."""
    hero("Применение модели", "Анализ сообщений",
         "Введите сообщение, вставьте список или загрузите файл. Результат появляется "
         "сразу, а панель управления справа применяет изменения без повторного запуска.",
         ["Одиночный анализ", "Пакетная обработка", "Загрузка файла", "Выгрузка результатов"])

    versions = available_versions()
    if not versions:
        st.warning("Нет сохранённых моделей. Откройте раздел «Обучение модели» и обучите первую версию.")
        return

    if "results" not in st.session_state:
        st.session_state["results"] = []

    left, right = st.columns([1.6, 1])

    with right:
        panel_open("Панель управления", sticky=True)
        version = st.selectbox("Версия модели", versions, index=len(versions) - 1, key="ctl_version")
        meta = read_meta(version)
        if meta:
            st.caption(f"Алгоритм: {meta.get('algorithm')} · представление: {meta.get('representation')} · "
                       f"Accuracy: {meta.get('accuracy')}")
        threshold = st.slider("Порог уверенности", 0.0, 1.0, 0.55, 0.05, key="ctl_threshold")
        st.caption("Ниже порога сообщение направляется на ручную проверку.")
        class_filter = st.multiselect("Показывать классы", LABEL_ORDER, default=LABEL_ORDER,
                                      format_func=lambda k: LABEL_RU[k], key="ctl_classes")
        query = st.text_input("Поиск по тексту", "", key="ctl_query")
        sort_by = st.selectbox("Сортировка",
                               ["Сначала новые", "Уверенность по убыванию",
                                "Уверенность по возрастанию", "По алфавиту"], key="ctl_sort")
        page_size = st.number_input("Записей на странице", 3, 50, 8, step=1, key="ctl_size")
        show_probs = st.checkbox("Показывать вероятности классов", True, key="ctl_probs")
        only_flagged = st.checkbox("Только требующие проверки", False, key="ctl_flagged")

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Пример", key="ctl_sample", **stretch(st.button)):
                st.session_state["single_text"] = DEMO_MESSAGES[np.random.randint(0, len(DEMO_MESSAGES))]
        with b2:
            if st.button("Сброс", key="ctl_reset", **stretch(st.button)):
                for key in ["ctl_query", "ctl_flagged", "ctl_probs", "ctl_sort", "ctl_classes"]:
                    st.session_state.pop(key, None)
                st.session_state["results"] = []
                st.rerun()
        panel_close()

    with left:
        tab_single, tab_bulk, tab_file = st.tabs(["Одно сообщение", "Список сообщений", "Файл CSV"])

        with tab_single:
            if "single_text" not in st.session_state:
                st.session_state["single_text"] = DEMO_MESSAGES[0]
            text = st.text_area("Текст сообщения", height=118, key="single_text")
            if text.strip():
                try:
                    item = analyze([text.strip()], version)[0]
                    message_card(item, threshold)
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("Сохранить в историю", key="save_single", **stretch(st.button)):
                            db_insert([(datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                        item["text"], item["label"], round(item["confidence"], 4),
                                        int(version), int(item["confidence"] < threshold), "manual")])
                            st.success("Запись сохранена в базе данных.")
                    with c2:
                        if st.button("В выборку валидации", key="to_validation", **stretch(st.button)):
                            val_add(item["text"], item["label"], source="из анализа",
                                    note="Проверьте и уточните метку вручную")
                            st.success("Сообщение добавлено в выборку. Уточните метку в разделе валидации.")
                except Exception as exc:
                    st.error(f"Не удалось применить модель: {exc}")

        with tab_bulk:
            bulk = st.text_area("Сообщения, по одному в строке",
                                value="\n".join(DEMO_MESSAGES[:6]), height=176, key="bulk_text")
            if st.button("Анализировать список", key="run_bulk", **stretch(st.button)):
                items = [t.strip() for t in bulk.split("\n") if t.strip()]
                if not items:
                    st.warning("Введите хотя бы одно сообщение.")
                else:
                    try:
                        with st.spinner("Обработка сообщений..."):
                            st.session_state["results"] = analyze(items, version)
                            st.session_state["results_version"] = int(version)
                        st.success(f"Обработано сообщений: {len(items)}")
                    except Exception as exc:
                        st.error(f"Ошибка обработки: {exc}")

        with tab_file:
            uploaded = st.file_uploader("Файл CSV с колонкой текста", type=["csv"], key="analysis_file")
            if uploaded is not None:
                try:
                    frame = pd.read_csv(uploaded, sep=None, engine="python")
                    column = st.selectbox("Колонка с текстом", list(frame.columns), key="file_column")
                    limit = st.slider("Обрабатывать первых строк", 10, 2000, 200, step=10)
                    if st.button("Анализировать файл", key="run_file", **stretch(st.button)):
                        items = frame[column].astype(str).head(int(limit)).tolist()
                        with st.spinner("Обработка файла..."):
                            st.session_state["results"] = analyze(items, version)
                            st.session_state["results_version"] = int(version)
                        st.success(f"Обработано строк: {len(items)}")
                except Exception as exc:
                    st.error(f"Не удалось прочитать файл: {exc}")

    results = st.session_state.get("results", [])
    if not results:
        st.info("Результаты пакетной обработки появятся здесь. Откройте вкладку «Список сообщений» и нажмите анализ.")
        return

    st.markdown("### Результаты обработки")

    filtered = []
    for item in results:
        if item["label"] not in class_filter:
            continue
        if query and query.lower() not in item["text"].lower():
            continue
        if only_flagged and item["confidence"] >= threshold:
            continue
        filtered.append(item)

    if sort_by == "Уверенность по убыванию":
        filtered.sort(key=lambda r: -r["confidence"])
    elif sort_by == "Уверенность по возрастанию":
        filtered.sort(key=lambda r: r["confidence"])
    elif sort_by == "По алфавиту":
        filtered.sort(key=lambda r: r["text"].lower())

    flagged = sum(1 for r in filtered if r["confidence"] < threshold)
    mean_conf = float(np.mean([r["confidence"] for r in filtered])) if filtered else 0.0

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        kpi("Всего обработано", len(results), "Сообщений в текущем наборе", PALETTE["violet"])
    with m2:
        kpi("Показано", len(filtered), "После фильтрации и поиска", PALETTE["info"])
    with m3:
        kpi("На проверку", flagged, f"Порог уверенности {threshold:.2f}", PALETTE["neutral"])
    with m4:
        kpi("Средняя уверенность", f"{mean_conf * 100:.1f}%", "По отображаемым записям", PALETTE["teal"])

    st.write("")
    visible = filtered[: int(page_size)]
    if not visible:
        st.warning("Под текущие фильтры не подходит ни одно сообщение.")
    for item in visible:
        message_card(item, threshold, show_probs)

    frame = pd.DataFrame([{
        "Сообщение": r["text"], "Тональность": LABEL_RU[r["label"]],
        "Уверенность": round(r["confidence"], 4),
        "Негативная": round(r["probabilities"].get("negative", 0), 4),
        "Нейтральная": round(r["probabilities"].get("neutral", 0), 4),
        "Позитивная": round(r["probabilities"].get("positive", 0), 4),
        "Статус": "Проверить вручную" if r["confidence"] < threshold else "Принято",
    } for r in filtered])

    if not frame.empty:
        a1, a2, a3 = st.columns(3)
        payload, filename, mime = export_frame(frame)
        with a1:
            st.download_button("Выгрузить результаты", payload, filename, mime,
                               key="dl_results", **stretch(st.download_button))
        with a2:
            if st.button("Сохранить всё в историю", key="save_all", **stretch(st.button)):
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                used = st.session_state.get("results_version", version)
                db_insert([(now, r["text"], r["label"], round(r["confidence"], 4), int(used),
                            int(r["confidence"] < threshold), "batch") for r in filtered])
                st.success(f"В базу данных добавлено записей: {len(filtered)}")
        with a3:
            if st.button("Очистить результаты", key="clear_results", **stretch(st.button)):
                st.session_state["results"] = []
                st.rerun()


def page_validation():
    """Раздел ручной разметки реальных сообщений и проверки качества на них."""
    hero("Проверка на реальных данных", "Валидация на отзывах",
         "Соберите сообщения об университете, разметьте их вручную и проверьте, "
         "как обученная модель работает на реальных данных. Метрики, матрица ошибок "
         "и список расхождений пересчитываются сразу после любого изменения.",
         ["Ручная разметка", "Источник сообщения", "Метрики на реальных данных", "Выгрузка в отчёт"])

    versions = available_versions()
    if not versions:
        st.warning("Нет сохранённых моделей. Обучите модель, чтобы сравнивать предсказания с разметкой.")
        return

    samples = val_fetch()
    templates = int((samples["origin"] == "template").sum()) if not samples.empty else 0
    if templates:
        st.warning(
            f"В выборке {templates} шаблонных сообщений. Они предназначены только для показа работы раздела. "
            "Замените их реально собранными сообщениями об университете и укажите источник: "
            "сообщество ВКонтакте, Telegram-канал, сайт отзывов. Сгенерированные данные в работе не используются."
        )

    if "val_undo" not in st.session_state:
        st.session_state["val_undo"] = []

    left, right = st.columns([1.6, 1])

    with right:
        panel_open("Панель управления", sticky=True)
        version = st.selectbox("Версия модели", versions, index=len(versions) - 1, key="val_version")
        threshold = st.slider("Порог уверенности", 0.0, 1.0, 0.55, 0.05, key="val_threshold")
        view_name = st.selectbox("Сохранённое представление", list(SAVED_VIEWS.keys()), key="val_view")
        if st.button("Применить представление", key="val_apply_view", **stretch(st.button)):
            preset = SAVED_VIEWS[view_name]
            st.session_state["val_classes"] = list(preset["classes"])
            st.session_state["val_mismatch"] = preset["mismatch"]
            st.session_state["val_query"] = preset["query"]
            st.session_state["val_sort"] = preset["sort"]
            st.rerun()
        class_filter = st.multiselect("Классы разметки", LABEL_ORDER, default=LABEL_ORDER,
                                      format_func=lambda k: LABEL_RU[k], key="val_classes")
        query = st.text_input("Поиск по тексту", "", key="val_query")
        sort_by = st.selectbox("Сортировка",
                               ["Сначала новые", "Сначала старые", "Уверенность по убыванию",
                                "Уверенность по возрастанию", "По алфавиту"], key="val_sort")
        page_size = st.number_input("Карточек на странице", 3, 60, 8, step=1, key="val_size")
        show_probs = st.checkbox("Показывать вероятности", True, key="val_probs")
        only_mismatch = st.checkbox("Только ошибки модели", False, key="val_mismatch")
        only_low = st.checkbox("Только низкая уверенность", False, key="val_low")

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Шаблон", key="val_random", **stretch(st.button)):
                message, label = VALIDATION_TEMPLATES[np.random.randint(0, len(VALIDATION_TEMPLATES))]
                st.session_state["val_new_message"] = message
                st.session_state["val_new_label"] = label
        with b2:
            if st.button("Сброс", key="val_reset", **stretch(st.button)):
                for key in ["val_classes", "val_mismatch", "val_low", "val_query", "val_sort", "val_probs"]:
                    st.session_state.pop(key, None)
                st.rerun()
        panel_close()

    with left:
        tab_add, tab_import = st.tabs(["Добавить сообщение", "Загрузить список"])

        with tab_add:
            if "val_new_message" not in st.session_state:
                st.session_state["val_new_message"] = ""
            if "val_new_label" not in st.session_state:
                st.session_state["val_new_label"] = "positive"
            message = st.text_area("Текст сообщения", height=110, key="val_new_message",
                                   placeholder="Скопируйте реальное сообщение об университете")
            c1, c2 = st.columns(2)
            with c1:
                true_label = st.selectbox("Метка по вашей оценке", LABEL_ORDER,
                                          format_func=lambda k: LABEL_RU[k], key="val_new_label")
            with c2:
                source = st.text_input("Источник сообщения", "", key="val_new_source",
                                       placeholder="vk.com/... или t.me/...")
            note = st.text_input("Примечание", "", key="val_new_note",
                                 placeholder="Например: сарказм, смешанная оценка")
            if st.button("Добавить в выборку", key="val_add_btn", **stretch(st.button)):
                if not message.strip():
                    st.warning("Введите текст сообщения.")
                else:
                    val_add(message.strip(), true_label, source.strip(), note.strip(), origin="manual")
                    st.success("Сообщение добавлено и размечено.")
                    st.rerun()

        with tab_import:
            st.caption("Файл CSV с колонками message и true_label. Допустимы метки negative, neutral, positive.")
            uploaded = st.file_uploader("Файл выборки", type=["csv"], key="val_upload")
            if uploaded is not None:
                try:
                    frame = pd.read_csv(uploaded, sep=None, engine="python")
                    st.dataframe(frame.head(10), hide_index=True, **stretch(st.dataframe))
                    columns = list(frame.columns)
                    msg_col = st.selectbox("Колонка с текстом", columns,
                                           index=columns.index("message") if "message" in columns else 0,
                                           key="val_up_msg")
                    lbl_col = st.selectbox("Колонка с меткой", columns,
                                           index=columns.index("true_label") if "true_label" in columns else 0,
                                           key="val_up_lbl")
                    src_col = st.selectbox("Колонка с источником", ["нет"] + columns, key="val_up_src")
                    if st.button("Загрузить выборку", key="val_import_btn", **stretch(st.button)):
                        added, skipped = 0, 0
                        for _, row in frame.iterrows():
                            text_value = str(row[msg_col]).strip()
                            label_value = str(row[lbl_col]).strip().lower()
                            if not text_value or label_value not in LABEL_TO_ID_LOCAL:
                                skipped += 1
                                continue
                            source_value = "" if src_col == "нет" else str(row[src_col])
                            val_add(text_value, label_value, source_value, "", origin="manual")
                            added += 1
                        st.success(f"Добавлено записей: {added}. Пропущено: {skipped}.")
                        st.rerun()
                except Exception as exc:
                    st.error(f"Не удалось прочитать файл: {exc}")

    samples = val_fetch()
    if samples.empty:
        st.info("Выборка пуста. Добавьте сообщения вручную или загрузите файл.")
        return

    with st.spinner("Сопоставление разметки и предсказаний..."):
        predictions = analyze(samples["message"].tolist(), version)

    rows = []
    for (_, sample), prediction in zip(samples.iterrows(), predictions):
        rows.append({
            "id": int(sample["id"]),
            "position": int(sample["position"]),
            "message": sample["message"],
            "true_label": sample["true_label"],
            "pred_label": prediction["label"],
            "confidence": float(prediction["confidence"]),
            "probabilities": prediction["probabilities"],
            "source": sample["source"],
            "note": sample["note"],
            "origin": sample["origin"],
            "created_at": sample["created_at"],
            "matched": sample["true_label"] == prediction["label"],
        })

    st.markdown("### Качество модели на размеченной выборке")

    y_true = [LABEL_TO_ID_LOCAL[r["true_label"]] for r in rows]
    y_pred = [LABEL_TO_ID_LOCAL[r["pred_label"]] for r in rows]
    accuracy = float(accuracy_score(y_true, y_pred))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    errors = sum(1 for r in rows if not r["matched"])
    low_conf = sum(1 for r in rows if r["confidence"] < threshold)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Сообщений в выборке", len(rows),
            f"Размечено вручную: {sum(1 for r in rows if r['origin'] == 'manual')}", PALETTE["violet"])
    with k2:
        kpi("Accuracy", f"{accuracy * 100:.2f}%", "На реальных сообщениях",
            PALETTE["positive"] if accuracy >= 0.70 else PALETTE["neutral"])
    with k3:
        kpi("F1-macro", f"{f1_macro:.4f}", "Среднее по трём классам", PALETTE["info"])
    with k4:
        kpi("Расхождений", errors, f"Низкая уверенность: {low_conf}", PALETTE["negative"])

    st.write("")
    chart_left, chart_right = st.columns([1.1, 1])

    with chart_left:
        matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        totals = matrix.sum(axis=1, keepdims=True)
        shares = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals > 0)
        fig, ax = plt.subplots(figsize=(5.4, 4.2))
        image = ax.imshow(shares, vmin=0, vmax=1, cmap=CMAP_DARK)
        names = [LABEL_RU[k] for k in LABEL_ORDER]
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8.5)
        ax.set_yticklabels(names, fontsize=8.5)
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Ручная разметка")
        ax.set_title("Матрица ошибок на реальных сообщениях", fontsize=10)
        for i in range(3):
            for j in range(3):
                value = shares[i, j]
                ax.text(j, i, f"{value:.2f}\n({matrix[i, j]})", ha="center", va="center",
                        color="#FFFFFF" if value > 0.45 else PALETTE["text"], fontsize=8.5)
        fig.patch.set_facecolor(PALETTE["surface"])
        ax.set_facecolor(PALETTE["surface"])
        ax.tick_params(colors=PALETTE["muted"])
        ax.title.set_color(PALETTE["text"])
        ax.xaxis.label.set_color(PALETTE["muted"])
        ax.yaxis.label.set_color(PALETTE["muted"])
        bar = fig.colorbar(image, ax=ax, fraction=0.046)
        bar.ax.tick_params(colors=PALETTE["muted"], labelsize=8)
        bar.outline.set_edgecolor(PALETTE["line"])
        fig.tight_layout()
        show_figure(fig, "validation_confusion")

    with chart_right:
        precision, recall, f1_values, support = precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1, 2], zero_division=0)
        positions = np.arange(3)
        width = 0.26
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        first = ax.bar(positions - width, precision, width, color=PALETTE["violet"], label="Precision")
        second = ax.bar(positions, recall, width, color=PALETTE["info"], label="Recall")
        third = ax.bar(positions + width, f1_values, width, color=PALETTE["teal"], label="F1")
        for bars in (first, second, third):
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{bar.get_height():.2f}", ha="center", color=PALETTE["text"], fontsize=7.5)
        ax.set_xticks(positions)
        ax.set_xticklabels([LABEL_RU[k] for k in LABEL_ORDER], fontsize=9)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Значение метрики")
        ax.set_title("Метрики по классам на реальных сообщениях", fontsize=10)
        style_axes(fig, ax)
        legend_style(ax, loc="upper right", ncol=3)
        fig.tight_layout()
        show_figure(fig, "validation_per_class")
        st.dataframe(pd.DataFrame({
            "Класс": [LABEL_RU[k] for k in LABEL_ORDER],
            "Сообщений": support,
            "Precision": np.round(precision, 4),
            "Recall": np.round(recall, 4),
            "F1": np.round(f1_values, 4),
        }), hide_index=True, **stretch(st.dataframe))

    st.markdown("### Сообщения выборки")

    filtered = []
    for row in rows:
        if row["true_label"] not in class_filter:
            continue
        if query and query.lower() not in row["message"].lower():
            continue
        if only_mismatch and row["matched"]:
            continue
        if only_low and row["confidence"] >= threshold:
            continue
        filtered.append(row)

    if sort_by == "Сначала старые":
        filtered.sort(key=lambda r: r["id"])
    elif sort_by == "Уверенность по убыванию":
        filtered.sort(key=lambda r: -r["confidence"])
    elif sort_by == "Уверенность по возрастанию":
        filtered.sort(key=lambda r: r["confidence"])
    elif sort_by == "По алфавиту":
        filtered.sort(key=lambda r: r["message"].lower())

    st.caption(f"Показано {min(len(filtered), int(page_size))} из {len(filtered)} найденных сообщений")

    for row in filtered[: int(page_size)]:
        validation_card(row, threshold, show_probs)
        with st.expander(f"Изменить сообщение #{row['id']}"):
            edited_message = st.text_area("Текст", row["message"], key=f"edit_msg_{row['id']}", height=90)
            e1, e2 = st.columns(2)
            with e1:
                edited_label = st.selectbox("Метка", LABEL_ORDER,
                                            index=LABEL_ORDER.index(row["true_label"]),
                                            format_func=lambda k: LABEL_RU[k],
                                            key=f"edit_lbl_{row['id']}")
            with e2:
                edited_source = st.text_input("Источник", row["source"], key=f"edit_src_{row['id']}")
            edited_note = st.text_input("Примечание", row["note"], key=f"edit_note_{row['id']}")
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                if st.button("Сохранить", key=f"save_{row['id']}", **stretch(st.button)):
                    val_update(row["id"], edited_message.strip(), edited_label,
                               edited_source.strip(), edited_note.strip())
                    st.success("Изменения сохранены.")
                    st.rerun()
            with s2:
                if st.button("Выше", key=f"up_{row['id']}", **stretch(st.button)):
                    val_move(row["id"], -1)
                    st.rerun()
            with s3:
                if st.button("Ниже", key=f"down_{row['id']}", **stretch(st.button)):
                    val_move(row["id"], 1)
                    st.rerun()
            with s4:
                if st.button("Удалить", key=f"del_{row['id']}", **stretch(st.button)):
                    original = samples[samples["id"] == row["id"]].iloc[0].to_dict()
                    st.session_state["val_undo"] = [original]
                    val_delete([row["id"]])
                    st.rerun()

    if st.session_state["val_undo"]:
        u1, u2 = st.columns([1, 3])
        with u1:
            if st.button("Отменить удаление", key="val_undo_btn", **stretch(st.button)):
                val_restore(st.session_state["val_undo"])
                st.session_state["val_undo"] = []
                st.success("Сообщение восстановлено.")
                st.rerun()
        with u2:
            st.caption(f"Можно восстановить записей: {len(st.session_state['val_undo'])}")

    st.markdown("### Массовые действия и выгрузка")

    export = pd.DataFrame([{
        "ID": r["id"],
        "Сообщение": r["message"],
        "Ручная разметка": LABEL_RU[r["true_label"]],
        "Предсказание модели": LABEL_RU[r["pred_label"]],
        "Уверенность": round(r["confidence"], 4),
        "Негативная": round(r["probabilities"].get("negative", 0), 4),
        "Нейтральная": round(r["probabilities"].get("neutral", 0), 4),
        "Позитивная": round(r["probabilities"].get("positive", 0), 4),
        "Совпало": "да" if r["matched"] else "нет",
        "Статус": "Проверить вручную" if r["confidence"] < threshold else "Принято",
        "Источник": r["source"],
        "Примечание": r["note"],
        "Происхождение": "собрано вручную" if r["origin"] == "manual" else "шаблон",
    } for r in filtered])

    g1, g2, g3 = st.columns(3)
    payload, filename, mime = export_frame(export)
    with g1:
        st.download_button("Выгрузить выборку", payload, filename, mime,
                           key="dl_val_samples", **stretch(st.download_button))
    with g2:
        summary = pd.DataFrame([
            {"Показатель": "Сообщений в выборке", "Значение": len(rows)},
            {"Показатель": "Accuracy", "Значение": round(accuracy, 4)},
            {"Показатель": "F1-macro", "Значение": round(f1_macro, 4)},
            {"Показатель": "Расхождений", "Значение": errors},
            {"Показатель": "Низкая уверенность", "Значение": low_conf},
            {"Показатель": "Версия модели", "Значение": int(version)},
            {"Показатель": "Порог уверенности", "Значение": threshold},
        ])
        payload_s, name_s, mime_s = export_frame(summary)
        st.download_button("Выгрузить сводку метрик", payload_s, name_s, mime_s,
                           key="dl_val_summary", **stretch(st.download_button))
    with g3:
        bulk_ids = st.multiselect("ID для удаления", [r["id"] for r in filtered], key="val_bulk_ids")
        if st.button("Удалить выбранные", key="val_bulk_del",
                     disabled=not bulk_ids, **stretch(st.button)):
            originals = samples[samples["id"].isin(bulk_ids)].to_dict("records")
            st.session_state["val_undo"] = originals
            val_delete(bulk_ids)
            st.success(f"Удалено записей: {len(bulk_ids)}. Доступна отмена.")
            st.rerun()

    st.dataframe(export, hide_index=True, **stretch(st.dataframe))

    with st.expander("Очистить выборку полностью"):
        confirm = st.checkbox("Подтверждаю удаление всех сообщений выборки", key="val_clear_confirm")
        if st.button("Очистить выборку", disabled=not confirm, key="val_clear_btn",
                     **stretch(st.button)):
            st.session_state["val_undo"] = samples.to_dict("records")
            val_clear()
            st.session_state["val_seeded"] = True
            st.success("Выборка очищена. Доступна отмена удаления.")
            st.rerun()


def page_data():
    """Раздел загрузки и просмотра данных для обучения."""
    hero("Корпус обучения", "Данные",
         "Открытый размеченный корпус загружается по прямой ссылке. "
         "Выполняется аудит разметки, нормализация меток и контроль числа записей.",
         [DATASET_NAME, "Формат: CSV с табуляцией", "Классы сбалансированы"])

    panel_open("Источник данных")
    for url in DATASET_URLS:
        st.code(url, language="text")
    if st.button("Скачать заново", key="redownload", **stretch(st.button)):
        with st.spinner("Загрузка датасета..."):
            ok = download_dataset(force=True)
        if ok:
            get_dataset.clear()
            st.success("Датасет загружен.")
        else:
            st.error("Загрузка не удалась. Проверьте соединение.")
    panel_close()

    try:
        frame = get_dataset()
    except Exception as exc:
        st.error(f"Данные недоступны: {exc}")
        return

    counts = frame["sentiment"].value_counts().reindex([0, 1, 2]).fillna(0)
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        kpi("Всего записей", len(frame), "После аудита и очистки", PALETTE["violet"])
    with d2:
        kpi("Негативных", int(counts[0]), f"{counts[0] / len(frame) * 100:.1f}% корпуса", PALETTE["negative"])
    with d3:
        kpi("Нейтральных", int(counts[1]), f"{counts[1] / len(frame) * 100:.1f}% корпуса", PALETTE["neutral"])
    with d4:
        kpi("Позитивных", int(counts[2]), f"{counts[2] / len(frame) * 100:.1f}% корпуса", PALETTE["positive"])

    st.write("")
    left, right = st.columns([1, 1.25])
    with left:
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        bars = ax.bar([LABEL_RU[k] for k in LABEL_ORDER], counts.values,
                      color=[PALETTE[k] for k in LABEL_ORDER], width=0.56)
        for bar, value in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + counts.max() * 0.03,
                    f"{int(value)}", ha="center", color=PALETTE["text"],
                    fontsize=10, fontweight="bold")
        ax.set_ylabel("Количество записей")
        ax.set_title("Баланс классов в корпусе")
        ax.set_ylim(0, counts.max() * 1.2)
        style_axes(fig, ax)
        fig.tight_layout()
        show_figure(fig, "corpus_balance")

    with right:
        lengths = frame["text"].astype(str).str.split().str.len()
        fig, ax = plt.subplots(figsize=(6.6, 3.4))
        ax.hist(lengths.clip(upper=80), bins=32, color=PALETTE["info"], edgecolor="none")
        ax.axvline(float(lengths.mean()), color=PALETTE["magenta"], linestyle="--",
                   linewidth=1.5, label=f"Среднее {lengths.mean():.1f} слова")
        ax.set_xlabel("Число слов в сообщении")
        ax.set_ylabel("Частота")
        ax.set_title("Распределение длины текстов")
        style_axes(fig, ax)
        legend_style(ax, loc="upper right")
        fig.tight_layout()
        show_figure(fig, "corpus_lengths")

    st.markdown("### Просмотр записей")
    f1, f2 = st.columns([2, 1])
    with f1:
        search = st.text_input("Поиск по тексту корпуса", "", key="data_search")
    with f2:
        label_filter = st.selectbox("Класс", ["Все"] + LABEL_ORDER,
                                    format_func=lambda k: "Все классы" if k == "Все" else LABEL_RU[k],
                                    key="data_label")

    view = frame
    if search:
        view = view[view["text"].str.contains(search, case=False, na=False)]
    if label_filter != "Все":
        view = view[view["sentiment"] == LABEL_TO_ID_LOCAL[label_filter]]

    display = view.head(300).copy()
    display["sentiment"] = display["sentiment"].map(lambda i: LABEL_RU[ID_TO_LABEL[int(i)]])
    display = display.rename(columns={"text": "Текст", "sentiment": "Тональность"})
    st.caption(f"Показано {len(display)} из {len(view)} найденных записей")
    st.dataframe(display, hide_index=True, **stretch(st.dataframe))

    payload, filename, mime = export_frame(display)
    st.download_button("Выгрузить просмотренные записи", payload, filename, mime,
                       key="dl_corpus_view", **stretch(st.download_button))


def page_training():
    """Раздел обучения новой версии модели."""
    hero("Обучение", "Новая версия модели",
         "Настройте гиперпараметры и обучите многослойный перцептрон. "
         "Модель, векторизатор и метаданные сохраняются в репозиторий проекта.",
         ["Векторизация TF-IDF", "Ранняя остановка", "Сохранение метрик"])

    try:
        frame = get_dataset()
    except Exception as exc:
        st.error(f"Данные недоступны: {exc}")
        return

    panel_open("Гиперпараметры")
    c1, c2, c3 = st.columns(3)
    with c1:
        max_features = st.number_input("Размер словаря", 1000, 60000, int(MAX_FEATURES), step=1000)
        ngram_max = st.selectbox("Максимальная n-грамма", [1, 2, 3], index=1)
    with c2:
        hidden = st.selectbox("Скрытые слои", ["128,64", "128", "256,128", "64"], index=0)
        alpha = st.selectbox("L2-регуляризация", [0.0001, 0.001, 0.01], index=0)
    with c3:
        learning_rate = st.selectbox("Скорость обучения", [0.001, 0.0005, 0.0001], index=0)
        representation = st.selectbox("Представление текста", ["wordforms", "lemmas"], index=0)

    versions = available_versions()
    default_version = (max(versions) + 1) if versions else 1
    version = st.number_input("Номер сохраняемой версии", 1, 50, int(default_version))
    st.caption("Режим lemmas требует установленной библиотеки pymorphy3.")
    train_clicked = st.button("Обучить модель", key="train_btn", **stretch(st.button))
    panel_close()

    if not train_clicked:
        return

    texts = prepare_corpus(frame["text"].tolist(), representation)
    labels = frame["sentiment"].to_numpy()
    tr_text, te_text, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels)

    progress = st.progress(0.0, text="Векторизация текстов")
    vectorizer = build_vectorizer(tr_text, max_features=int(max_features),
                                  ngram_range=(1, int(ngram_max)))
    X_train = texts_to_features(vectorizer, tr_text)
    X_test = texts_to_features(vectorizer, te_text)
    progress.progress(0.35, text="Обучение нейронной сети")

    model = MLPClassifier(
        hidden_layer_sizes=tuple(int(x) for x in hidden.split(",")),
        activation="relu", solver="adam", alpha=float(alpha),
        learning_rate_init=float(learning_rate), batch_size=256, max_iter=40,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=8,
        tol=1e-4, random_state=42, verbose=False)
    model.fit(X_train, y_train)
    progress.progress(0.85, text="Оценка качества")

    predicted = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, predicted))
    f1_macro = float(f1_score(y_test, predicted, average="macro"))
    names = [ID_TO_LABEL[i] for i in sorted(ID_TO_LABEL)]
    progress.progress(1.0, text="Готово")

    r1, r2, r3 = st.columns(3)
    with r1:
        kpi("Accuracy", f"{accuracy:.4f}", "На тестовой выборке",
            PALETTE["positive"] if accuracy >= 0.70 else PALETTE["neutral"])
    with r2:
        kpi("F1-macro", f"{f1_macro:.4f}", "Среднее по трём классам", PALETTE["info"])
    with r3:
        kpi("Итераций", len(model.loss_curve_), "До ранней остановки", PALETTE["violet"])

    st.write("")
    left, right = st.columns([1.1, 1])
    with left:
        fig, ax = plt.subplots(figsize=(6.6, 3.4))
        ax.plot(range(1, len(model.loss_curve_) + 1), model.loss_curve_,
                color=PALETTE["magenta"], linewidth=2.2, marker="o", markersize=4,
                label="Потери на обучении")
        ax.set_xlabel("Итерация")
        ax.set_ylabel("Функция потерь")
        ax.set_title("Кривая обучения")
        style_axes(fig, ax)
        if getattr(model, "validation_scores_", None):
            ax2 = ax.twinx()
            ax2.plot(range(1, len(model.validation_scores_) + 1), model.validation_scores_,
                     color=PALETTE["teal"], linewidth=2.2, marker="s", markersize=4,
                     label="Accuracy на валидации")
            ax2.set_ylabel("Accuracy", color=PALETTE["teal"])
            ax2.tick_params(colors=PALETTE["teal"], labelsize=9)
            for spine in ax2.spines.values():
                spine.set_color(PALETTE["line"])
            legend_style(ax2, loc="lower right")
        legend_style(ax, loc="upper right")
        fig.tight_layout()
        show_figure(fig, f"learning_curve_v{int(version)}")

    with right:
        st.text(classification_report(y_test, predicted, target_names=names, digits=4))

    joblib.dump(model, os.path.join(MODELS_DIR, f"model{int(version)}.pkl"))
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, f"vectorizer_v{int(version)}.pkl"))
    meta = {"version": int(version), "algorithm": "mlp", "representation": representation,
            "analyzer": "word", "ngram": [1, int(ngram_max)], "max_features": int(max_features),
            "accuracy": round(accuracy, 4), "f1_macro": round(f1_macro, 4), "labels": ID_TO_LABEL}
    with open(os.path.join(MODELS_DIR, f"model{int(version)}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(MODELS_DIR, f"metrics_v{int(version)}.txt"), "w", encoding="utf-8") as f:
        f.write(f"Model version: {int(version)}\nAlgorithm: mlp\n")
        f.write(f"Accuracy: {accuracy:.4f}\nF1-macro: {f1_macro:.4f}\n")
        f.write(f"Target Accuracy: 0.70\nTarget achieved: {'Yes' if accuracy >= 0.70 else 'No'}\n")

    get_model.clear()
    if accuracy >= 0.70:
        st.success(f"Модель сохранена как model{int(version)}.pkl. Целевой уровень точности достигнут.")
    else:
        st.warning(f"Модель сохранена как model{int(version)}.pkl, но целевой уровень 70% не достигнут.")


def page_history():
    """Раздел истории предсказаний с поиском, фильтром и удалением."""
    hero("База данных", "История предсказаний",
         "Все выполненные анализы сохраняются в реляционной базе данных. "
         "Доступны поиск, фильтрация, сортировка, удаление и выгрузка.",
         ["SQLite", "Поиск и фильтры", "Выгрузка XLSX или CSV"])

    history = db_fetch()
    if history.empty:
        st.info("История пуста. Выполните анализ сообщений и сохраните результаты.")
        return

    c1, c2, c3, c4 = st.columns([2, 1.2, 1.2, 1])
    with c1:
        query = st.text_input("Поиск по тексту", "", key="hist_query")
    with c2:
        label_filter = st.multiselect("Классы", LABEL_ORDER, default=LABEL_ORDER,
                                      format_func=lambda k: LABEL_RU[k], key="hist_labels")
    with c3:
        sort_by = st.selectbox("Сортировка",
                               ["Сначала новые", "Сначала старые", "Уверенность по убыванию"],
                               key="hist_sort")
    with c4:
        flagged_only = st.checkbox("Только на проверку", False, key="hist_flagged")

    view = history.copy()
    if query:
        view = view[view["message"].str.contains(query, case=False, na=False)]
    if label_filter:
        view = view[view["label"].isin(label_filter)]
    if flagged_only:
        view = view[view["flagged"] == 1]
    if sort_by == "Сначала старые":
        view = view.sort_values("id")
    elif sort_by == "Уверенность по убыванию":
        view = view.sort_values("confidence", ascending=False)

    k1, k2, k3 = st.columns(3)
    with k1:
        kpi("Записей найдено", len(view), f"Всего в базе: {len(history)}", PALETTE["violet"])
    with k2:
        kpi("Средняя уверенность", f"{view['confidence'].mean() * 100:.1f}%" if len(view) else "0.0%",
            "По найденным записям", PALETTE["teal"])
    with k3:
        kpi("На ручную проверку", int(view["flagged"].sum()) if len(view) else 0,
            "Помечены при сохранении", PALETTE["neutral"])

    st.write("")
    display = view.rename(columns={
        "id": "ID", "created_at": "Время", "message": "Сообщение",
        "confidence": "Уверенность", "model_version": "Модель", "source": "Источник"}).copy()
    display["Тональность"] = view["label"].map(lambda k: LABEL_RU.get(k, k))
    display["Статус"] = view["flagged"].map(lambda f: "Проверить" if f else "Принято")
    display = display[["ID", "Время", "Сообщение", "Тональность", "Уверенность",
                       "Статус", "Модель", "Источник"]]
    st.dataframe(display, hide_index=True, **stretch(st.dataframe))

    a1, a2, a3 = st.columns(3)
    payload, filename, mime = export_frame(display)
    with a1:
        st.download_button("Выгрузить историю", payload, filename, mime,
                           key="dl_history", **stretch(st.download_button))
    with a2:
        ids = st.multiselect("ID для удаления", view["id"].tolist(), key="hist_delete_ids")
        if st.button("Удалить выбранные", key="hist_delete", disabled=not ids,
                     **stretch(st.button)):
            db_delete(ids)
            st.success(f"Удалено записей: {len(ids)}")
            st.rerun()
    with a3:
        confirm = st.checkbox("Подтверждаю полную очистку", key="hist_confirm")
        if st.button("Очистить историю", key="hist_clear", disabled=not confirm,
                     **stretch(st.button)):
            db_clear()
            st.session_state["seeded"] = True
            st.success("История очищена.")
            st.rerun()


def chart_metric_comparison(frame, title, key):
    """Строит сравнение Accuracy и F1-macro по конфигурациям."""
    labels = frame["key"].astype(str).tolist()
    accuracy = frame["accuracy"].astype(float).tolist()
    f1_macro = frame["f1_macro"].astype(float).tolist()

    positions = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.8, 3.9))
    first = ax.bar(positions - width / 2, accuracy, width, color=PALETTE["violet"], label="Accuracy")
    second = ax.bar(positions + width / 2, f1_macro, width, color=PALETTE["teal"], label="F1-macro")
    ax.axhline(0.70, color=PALETTE["neutral"], linestyle="--",
               linewidth=1.4, label="Целевой уровень 0.70")
    for bars in (first, second):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.014,
                    f"{bar.get_height():.3f}", ha="center", color=PALETTE["text"], fontsize=8.5)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Значение метрики")
    ax.set_title(title)
    style_axes(fig, ax)
    legend_style(ax, loc="lower right", ncol=3)
    fig.tight_layout()
    show_figure(fig, key)


def chart_per_class(frame_left, frame_right, label_left, label_right, title, key):
    """Строит сравнение F1 по классам для двух конфигураций."""
    columns = ["f1_negative", "f1_neutral", "f1_positive"]
    if not all(c in frame_left.index and c in frame_right.index for c in columns):
        return
    before = [float(frame_left[c]) for c in columns]
    after = [float(frame_right[c]) for c in columns]

    positions = np.arange(3)
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    first = ax.bar(positions - width / 2, before, width, color=PALETTE["info"], label=label_left)
    second = ax.bar(positions + width / 2, after, width, color=PALETTE["magenta"], label=label_right)
    for bars in (first, second):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.014,
                    f"{bar.get_height():.3f}", ha="center", color=PALETTE["text"], fontsize=8.5)
    ax.set_xticks(positions)
    ax.set_xticklabels([LABEL_RU[k] for k in LABEL_ORDER])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("F1-score")
    ax.set_title(title)
    style_axes(fig, ax)
    legend_style(ax, loc="lower right")
    fig.tight_layout()
    show_figure(fig, key)


def chart_confusion(version, title):
    """Строит матрицу ошибок в долях по строкам."""
    path = os.path.join(REPORTS_DIR, f"confusion_matrix_v{version}.csv")
    if not os.path.exists(path):
        return False
    frame = pd.read_csv(path, index_col=0)
    matrix = frame.to_numpy(dtype=float)
    totals = matrix.sum(axis=1, keepdims=True)
    shares = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals > 0)
    names = [LABEL_RU.get(str(i), str(i)) for i in frame.index]

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    image = ax.imshow(shares, vmin=0, vmax=1, cmap=CMAP_DARK)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8.5)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title(title, fontsize=10)
    for i in range(len(names)):
        for j in range(len(names)):
            value = shares[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="#FFFFFF" if value > 0.45 else PALETTE["text"], fontsize=9)
    fig.patch.set_facecolor(PALETTE["surface"])
    ax.set_facecolor(PALETTE["surface"])
    ax.tick_params(colors=PALETTE["muted"])
    ax.title.set_color(PALETTE["text"])
    ax.xaxis.label.set_color(PALETTE["muted"])
    ax.yaxis.label.set_color(PALETTE["muted"])
    bar = fig.colorbar(image, ax=ax, fraction=0.046)
    bar.ax.tick_params(colors=PALETTE["muted"], labelsize=8)
    bar.outline.set_edgecolor(PALETTE["line"])
    fig.tight_layout()
    show_figure(fig, f"confusion_v{version}")
    return True


def chart_learning_curves():
    """Строит кривые обучения сохранённых версий моделей."""
    series = []
    for version in available_versions():
        path = os.path.join(MODELS_DIR, f"model{version}.pkl")
        if not os.path.exists(path):
            continue
        try:
            obj = joblib.load(path)
        except Exception:
            continue
        members = obj["members"] if isinstance(obj, dict) and "members" in obj else [obj]
        for index, member in enumerate(members):
            loss = getattr(member, "loss_curve_", None)
            if not loss:
                continue
            suffix = f" ({index + 1})" if len(members) > 1 else ""
            series.append((f"model{version}{suffix}", loss, getattr(member, "validation_scores_", None)))
    if not series:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.9))
    for index, (label, loss, scores) in enumerate(series):
        color = CHART_HUES[index % len(CHART_HUES)]
        axes[0].plot(range(1, len(loss) + 1), loss, color=color,
                     linewidth=2.1, marker="o", markersize=3.5, label=label)
        if scores:
            axes[1].plot(range(1, len(scores) + 1), scores, color=color,
                         linewidth=2.1, marker="s", markersize=3.5, label=label)
    axes[0].set_xlabel("Итерация")
    axes[0].set_ylabel("Функция потерь на обучении")
    axes[0].set_title("Кривые обучения")
    axes[1].set_xlabel("Итерация")
    axes[1].set_ylabel("Accuracy на валидации")
    axes[1].set_title("Качество на валидации по итерациям")
    for ax in axes:
        style_axes(fig, ax)
        legend_style(ax, loc="best")
    fig.tight_layout()
    show_figure(fig, "learning_curves")
    return True


def page_compare():
    """Раздел сравнения нескольких вариантов моделей."""
    hero("Эксперименты", "Сравнение моделей",
         "Результаты сравнительных экспериментов: классы алгоритмов, схемы представления "
         "текста, гиперпараметры и топология. Таблицы и графики готовы для отчёта.",
         ["Accuracy", "F1-macro", "Матрицы ошибок", "Кривые обучения"])

    algorithm = load_report("algorithm_comparison.csv")
    representation = load_report("representation_comparison.csv")
    hyper = load_report("model_comparison.csv")

    versions = available_versions()
    metas = [(v, read_meta(v)) for v in versions if read_meta(v).get("accuracy") is not None]
    if len(metas) >= 2:
        st.markdown("### Сохранённые версии")
        frame = pd.DataFrame({
            "key": [f"model{v}" for v, _ in metas],
            "accuracy": [m["accuracy"] for _, m in metas],
            "f1_macro": [m.get("f1_macro", 0) for _, m in metas]})
        chart_metric_comparison(frame, "Метрики сохранённых версий модели", "saved_versions")

    if algorithm is not None:
        st.markdown("### Сравнение классов алгоритмов")
        st.dataframe(algorithm, hide_index=True, **stretch(st.dataframe))
        chart_metric_comparison(algorithm, "Классы алгоритмов при одинаковых признаках", "algorithm_metrics")
        if "mlp" in algorithm["key"].values and "ensemble" in algorithm["key"].values:
            chart_per_class(algorithm[algorithm["key"] == "mlp"].iloc[0],
                            algorithm[algorithm["key"] == "ensemble"].iloc[0],
                            "Перцептрон", "Ансамбль",
                            "F1 по классам: перцептрон и ансамбль", "algorithm_per_class")
        payload, name, mime = export_frame(algorithm)
        st.download_button("Выгрузить algorithm_comparison", payload, name, mime,
                           key="dl_alg_csv", **stretch(st.download_button))

    if representation is not None:
        st.markdown("### Влияние представления текста")
        st.dataframe(representation, hide_index=True, **stretch(st.dataframe))
        chart_metric_comparison(representation, "Схемы представления текста", "representation_metrics")
        payload, name, mime = export_frame(representation)
        st.download_button("Выгрузить representation_comparison", payload, name, mime,
                           key="dl_rep_csv", **stretch(st.download_button))

    if hyper is not None:
        st.markdown("### Гиперпараметры и топология")
        st.dataframe(hyper, hide_index=True, **stretch(st.dataframe))
        chart_metric_comparison(hyper, "Перебор гиперпараметров и топологии", "hyper_metrics")
        payload, name, mime = export_frame(hyper)
        st.download_button("Выгрузить model_comparison", payload, name, mime,
                           key="dl_hyp_csv", **stretch(st.download_button))

    st.markdown("### Матрицы ошибок")
    columns = st.columns(2)
    drawn = 0
    for index, version in enumerate(versions[:2]):
        with columns[index]:
            if chart_confusion(version, f"Матрица ошибок (доли): model{version}"):
                drawn += 1
    if not drawn:
        st.info("Матрицы ошибок не найдены в каталоге reports.")

    st.markdown("### Кривые обучения")
    if not chart_learning_curves():
        st.info("История обучения сохранённых моделей недоступна.")

    if algorithm is None and representation is None and hyper is None and not metas:
        st.info("Отчёты экспериментов не найдены. Выполните python -m src.model_selection")


def page_math():
    """Математическое описание модели и метрик для пояснительной записки."""
    hero("Пояснительная записка", "Математическое описание",
         "Формальное описание векторизации, архитектуры нейронной сети, функции потерь, "
         "оптимизации и метрик качества. Раздел соответствует требованию наличия "
         "математического описания модели в работе.",
         ["TF-IDF", "Многослойный перцептрон", "Кросс-энтропия", "Adam", "Метрики"])

    st.markdown("### 1. Векторное представление текста")
    st.markdown(
        "Текст преобразуется в вектор признаков методом TF-IDF. Для терма $t$ и документа $d$ "
        "вес вычисляется как произведение частоты терма на обратную документную частоту:")
    st.latex(r"\mathrm{tf\text{-}idf}(t, d, D) = \mathrm{tf}(t, d) \cdot \mathrm{idf}(t, D)")
    st.markdown("Используется сублинейное масштабирование частоты и сглаженная обратная частота:")
    st.latex(r"\mathrm{tf}(t, d) = 1 + \ln f_{t,d}, \qquad "
             r"\mathrm{idf}(t, D) = \ln \frac{1 + |D|}{1 + |\{d \in D : t \in d\}|} + 1")
    st.markdown("Полученный вектор нормируется по евклидовой норме:")
    st.latex(r"\mathbf{x} = \frac{\mathbf{v}}{\lVert \mathbf{v} \rVert_2}, \qquad "
             r"\mathbf{x} \in \mathbb{R}^{n}, \quad n = 15000")
    st.caption("Словарь включает униграммы и биграммы, что позволяет учитывать отрицания вида «не понравилось».")

    st.markdown("### 2. Архитектура нейронной сети")
    st.markdown(
        "Классификатор — многослойный перцептрон с двумя скрытыми слоями. "
        "Прямое распространение сигнала описывается последовательностью преобразований:")
    st.latex(r"\mathbf{h}_1 = \mathrm{ReLU}(W_1 \mathbf{x} + \mathbf{b}_1), \qquad W_1 \in \mathbb{R}^{128 \times n}")
    st.latex(r"\mathbf{h}_2 = \mathrm{ReLU}(W_2 \mathbf{h}_1 + \mathbf{b}_2), \qquad W_2 \in \mathbb{R}^{64 \times 128}")
    st.latex(r"\mathbf{z} = W_3 \mathbf{h}_2 + \mathbf{b}_3, \qquad W_3 \in \mathbb{R}^{3 \times 64}")
    st.markdown("Функция активации скрытых слоёв:")
    st.latex(r"\mathrm{ReLU}(u) = \max(0, u)")
    st.markdown("Выходной слой нормируется функцией softmax, дающей распределение вероятностей по трём классам:")
    st.latex(r"\hat{y}_k = \mathrm{softmax}(\mathbf{z})_k = \frac{e^{z_k}}{\sum_{j=1}^{3} e^{z_j}}, "
             r"\qquad \sum_{k=1}^{3} \hat{y}_k = 1")

    st.markdown("### 3. Функция потерь и регуляризация")
    st.markdown("Обучение минимизирует категориальную кросс-энтропию с L2-регуляризацией весов:")
    st.latex(r"\mathcal{L}(W, b) = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{3} "
             r"y_{ik} \ln \hat{y}_{ik} \; + \; \frac{\alpha}{2N} \sum_{l} \lVert W_l \rVert_F^2")
    st.caption("Параметр регуляризации alpha = 0.0001. Регуляризация ограничивает рост весов и снижает переобучение.")

    st.markdown("### 4. Оптимизация")
    st.markdown("Обновление параметров выполняется методом Adam с экспоненциальными оценками моментов градиента:")
    st.latex(r"\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1) \mathbf{g}_t, \qquad "
             r"\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2")
    st.latex(r"\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad "
             r"\hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}")
    st.latex(r"\theta_t = \theta_{t-1} - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}")
    st.caption("Начальная скорость обучения eta = 0.001, размер пакета 256, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8.")

    st.markdown("### 5. Ансамблевое решение")
    st.markdown("Итоговая модель усредняет вероятности перцептрона и логистической регрессии:")
    st.latex(r"\hat{y}^{\,\mathrm{ens}}_k = w_1 \hat{y}^{\,\mathrm{mlp}}_k + w_2 \hat{y}^{\,\mathrm{lr}}_k, "
             r"\qquad w_1 = w_2 = 0.5")
    st.latex(r"\hat{c} = \arg\max_k \hat{y}^{\,\mathrm{ens}}_k")
    st.markdown("Логистическая регрессия моделирует вероятности напрямую:")
    st.latex(r"P(y = k \mid \mathbf{x}) = \frac{e^{\mathbf{w}_k^{\top} \mathbf{x} + b_k}}"
             r"{\sum_{j=1}^{3} e^{\mathbf{w}_j^{\top} \mathbf{x} + b_j}}")

    st.markdown("### 6. Избирательная классификация")
    st.markdown("Решение принимается автоматически только при достаточной уверенности:")
    st.latex(r"\mathrm{decision}(\mathbf{x}) = \begin{cases} "
             r"\arg\max_k \hat{y}_k, & \max_k \hat{y}_k \ge \tau \\ "
             r"\text{ручная проверка}, & \max_k \hat{y}_k < \tau \end{cases}")
    st.caption("Порог tau по умолчанию равен 0.55. Приём снижает число ошибочных автоматических решений на границе классов.")

    st.markdown("### 7. Метрики качества")
    st.latex(r"\mathrm{Accuracy} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}[\hat{c}_i = c_i]")
    st.latex(r"\mathrm{Precision}_k = \frac{TP_k}{TP_k + FP_k}, \qquad "
             r"\mathrm{Recall}_k = \frac{TP_k}{TP_k + FN_k}")
    st.latex(r"F1_k = \frac{2 \, \mathrm{Precision}_k \, \mathrm{Recall}_k}"
             r"{\mathrm{Precision}_k + \mathrm{Recall}_k}")
    st.latex(r"F1_{\mathrm{macro}} = \frac{1}{3} \sum_{k=1}^{3} F1_k")
    st.caption("Макроусреднение придаёт равный вес всем классам и потому информативно при их дисбалансе.")

    st.markdown("### 8. Проверка значимости различий")
    st.markdown("Сравнение двух классификаторов на одной тестовой выборке выполняется парным критерием Макнемара:")
    st.latex(r"\chi^2 = \frac{(|b - c| - 1)^2}{b + c}")
    st.caption("b и c — числа сообщений, на которых модели расходятся в правильности ответа. "
               "Статистика сравнивается с распределением хи-квадрат с одной степенью свободы.")

    st.markdown("### 9. Гиперпараметры итоговых моделей")
    versions = available_versions()
    rows = []
    for version in versions:
        meta = read_meta(version)
        if meta:
            rows.append({
                "Версия": version,
                "Алгоритм": meta.get("algorithm"),
                "Представление": meta.get("representation"),
                "n-граммы": str(meta.get("ngram")),
                "Признаков": meta.get("max_features"),
                "Accuracy": meta.get("accuracy"),
                "F1-macro": meta.get("f1_macro"),
            })
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, **stretch(st.dataframe))
        payload, name, mime = export_frame(pd.DataFrame(rows))
        st.download_button("Выгрузить таблицу гиперпараметров", payload, name, mime,
                           key="dl_hyperparams", **stretch(st.download_button))

    st.markdown("### 10. Схема обработки сообщения")
    stages = [
        ("Исходный текст", "Сообщение из социальной сети или отзыва", PALETTE["info"]),
        ("Очистка и нормализация", "Удаление ссылок и тегов, приведение регистра", PALETTE["violet"]),
        ("TF-IDF векторизация", "Разреженный вектор: униграммы и биграммы", PALETTE["magenta"]),
        ("Скрытые слои ReLU", "Два полносвязных слоя: 128 и 64 нейрона", PALETTE["teal"]),
        ("Выходной слой softmax", "Три вероятности классов тональности", PALETTE["neutral"]),
        ("Порог уверенности", "Автометка либо ручная проверка сообщения", PALETTE["positive"]),
    ]

    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    fig.patch.set_facecolor(PALETTE["surface"])
    ax.set_facecolor(PALETTE["surface"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box_height = 0.125
    gap = 0.045

    for index, (title, description, color) in enumerate(stages):
        top = 1.0 - index * (box_height + gap)
        bottom = top - box_height
        center = bottom + box_height / 2

        ax.add_patch(plt.Rectangle((0.02, bottom), 0.96, box_height,
                                   facecolor=color, alpha=0.18,
                                   edgecolor=color, linewidth=1.4))
        ax.add_patch(plt.Rectangle((0.02, bottom), 0.010, box_height,
                                   facecolor=color, edgecolor="none"))
        ax.text(0.062, center, str(index + 1), ha="center", va="center",
                color=PALETTE["ink"], fontsize=9.5, fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.34", facecolor=color, edgecolor="none"))
        ax.text(0.105, center, title, ha="left", va="center",
                color=PALETTE["text"], fontsize=11)
        ax.text(0.44, center, description, ha="left", va="center",
                color=PALETTE["muted"], fontsize=9.5)

        if index < len(stages) - 1:
            ax.annotate("",
                        xy=(0.5, bottom - gap + 0.006),
                        xytext=(0.5, bottom - 0.006),
                        arrowprops=dict(arrowstyle="-|>", color=PALETTE["muted"],
                                        linewidth=1.4, shrinkA=0, shrinkB=0))

    fig.tight_layout()
    show_figure(fig, "pipeline_scheme")


def page_help():
    """Справка по системе с обязательным указанием автора работы."""
    hero("Документация", "Справка по системе",
         "Назначение разделов, порядок работы, описание классов тональности "
         "и порога уверенности, команды запуска из командной строки.",
         [f"Автор: {AUTHOR}", ORGANIZATION])

    html(f"""
<div class="panel">
<div class="panel-title">Сведения о работе</div>
<p><b>Автор:</b> {AUTHOR}</p>
<p><b>Тема ВКР:</b> {TOPIC}</p>
<p><b>Организация:</b> {ORGANIZATION}</p>
<p><b>Назначение:</b> повышение эффективности мониторинга репутации университета
в социальных сетях за счёт автоматизированной классификации тональности сообщений.</p>
</div>
    """)

    st.write("")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Порядок работы")
        st.markdown(
            "1. **Данные** — загрузка размеченного корпуса по прямой ссылке, аудит разметки.\n"
            "2. **Обучение модели** — настройка гиперпараметров, обучение, сохранение версии.\n"
            "3. **Анализ сообщений** — применение модели к тексту, списку или файлу.\n"
            "4. **Валидация на отзывах** — ручная разметка реальных сообщений и проверка качества.\n"
            "5. **История** — просмотр сохранённых предсказаний, поиск и выгрузка.\n"
            "6. **Сравнение моделей** — метрики и графики нескольких вариантов.\n"
            "7. **Математическое описание** — формулы для пояснительной записки."
        )
        st.markdown("#### Классы тональности")
        st.table(pd.DataFrame({
            "Класс": [LABEL_RU[k] for k in LABEL_ORDER],
            "Содержание": [
                "Негативная оценка, жалоба, критика",
                "Фактическое сообщение без выраженной оценки",
                "Позитивная оценка, одобрение, благодарность",
            ],
        }))

    with right:
        st.markdown("#### Порог уверенности")
        st.markdown(
            "Если максимальная вероятность класса ниже порога, сообщение не классифицируется "
            "автоматически, а направляется на ручную проверку. Приём избирательной классификации "
            "снижает число ошибочных автоматических решений на границе классов, которая по "
            "матрице ошибок даёт основную долю ошибок."
        )
        st.markdown("#### Требование к реальным данным")
        st.markdown(
            "Сообщения для раздела валидации собираются вручную из открытых источников "
            "с указанием ссылки. Разметка выполняется автором работы. "
            "Сгенерированные сообщения в работе не используются."
        )
        st.markdown("#### Команды запуска")
        st.code(
            "python -m src.data_loader\n"
            "python -m src.train\n"
            "python -m src.model_selection\n"
            "python -m src.evaluate\n"
            "python -m streamlit run app/streamlit_app.py",
            language="bash",
        )
        st.markdown("#### Хранение результатов")
        st.markdown(
            "Модели сохраняются в каталог models вместе с векторизаторами и метаданными. "
            "Отчёты и графики — в каталог reports. История предсказаний и выборка валидации — "
            "в базе данных SQLite."
        )


def main():
    """Точка входа веб-приложения."""
    inject_styles()
    ensure_database()
    seed_history()
    val_seed()

    html(f"""
<div style="padding:6px 4px 16px">
<div style="font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:{PALETTE['teal']};font-weight:800">Сентимент-анализ</div>
<div style="font-size:20px;font-weight:800;margin-top:6px;line-height:1.2">Мониторинг<br>репутации</div>
</div>
    """)

    page = st.sidebar.radio(
        "Раздел",
        ["Обзор", "Анализ сообщений", "Валидация на отзывах", "Данные",
         "Обучение модели", "История", "Сравнение моделей",
         "Математическое описание", "Справка"],
        label_visibility="collapsed",
    )

    versions = available_versions()
    validation = val_fetch()
    manual = int((validation["origin"] == "manual").sum()) if not validation.empty else 0

    st.sidebar.markdown("---")
    html(f"""
<div style="font-size:12.5px;color:{PALETTE['muted']}">Моделей сохранено: <b style="color:{PALETTE['text']}">{len(versions)}</b><br>Размечено вручную: <b style="color:{PALETTE['teal']}">{manual}</b><br>Целевая точность: <b style="color:{PALETTE['positive']}">70%</b></div>
    """)
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Автор: {AUTHOR}")
    st.sidebar.caption(TOPIC)

    if page == "Обзор":
        page_overview()
    elif page == "Анализ сообщений":
        page_analysis()
    elif page == "Валидация на отзывах":
        page_validation()
    elif page == "Данные":
        page_data()
    elif page == "Обучение модели":
        page_training()
    elif page == "История":
        page_history()
    elif page == "Сравнение моделей":
        page_compare()
    elif page == "Математическое описание":
        page_math()
    else:
        page_help()


if __name__ == "__main__":
    main()