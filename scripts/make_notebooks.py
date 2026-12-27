"""
Генератор всех ноутбуков проекта.
Запуск: python scripts/make_notebooks.py
Создаёт book/00_intro.ipynb ... book/05_analysis_demo.ipynb
"""

from pathlib import Path
import nbformat as nbf


def cell_md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def cell_code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def make_notebook(path: Path, cells: list):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nbf.write(nb, str(path))
    print(f"[OK] {path}")


# ----------------------------------------------------------------------
# 00_intro
# ----------------------------------------------------------------------
def build_00_intro(book: Path):
    cells = [
        cell_md("""
# Многозадачный анализ отзывов на русском языке

**Проект:** из одного текста отзыва извлекаем сразу три слоя информации:
1. **Тональность** — negative / neutral / positive
2. **Эмоциональная окраска** — joy / sadness / anger / surprise / fear / no_emotion
3. **Ключевые фразы** — что именно упоминается в отзыве

Этот ноутбук — введение. Здесь мы не пишем код анализа,
а обосновываем выбор моделей, метрик и датасета.
"""),
        cell_md("""
## Постановка задачи

**Дано:** тексты отзывов на русском языке (товары, услуги, фильмы).

**Требуется:** для каждого отзыва получить:
- метку тональности (negative / neutral / positive),
- метку эмоции (одна из 6),
- список ключевых фраз.

**Практическая ценность:**
- автоматический мониторинг обратной связи,
- сортировка отзывов по проблемным темам,
- выявление негатива на ранних этапах,
- дашборд для продуктовой команды.
"""),
        cell_md("""
## Выбор моделей

| Слой | Модель | Задача | Архитектура |
|---|---|---|---|
| Тональность | `seara/rubert-tiny2-russian-sentiment` | классификация (3 класса) | ruBERT-tiny2 |
| Эмоции | `cointegrated/rubert-tiny2-cedr-emotion-detection` | классификация (6 классов) | ruBERT-tiny2 |
| Ключевые фразы | `denis-gordeev/rut5-keyphrase` | seq2seq-генерация | ruT5 |

**Почему именно эти модели:**

- `rubert-tiny2` — лёгкая (29M параметров), быстро работает на CPU, хорошо переносит русскоязычные тексты;
- `rut5-keyphrase` — специализирована под русский язык, генерирует осмысленные связные фразы;
- все три доступны на Hugging Face и **не требуют обучения с нуля**.

**Почему не одна большая модель:** многозадачность через ансамбль
проще отлаживать и дешевле по инференсу.
"""),
        cell_md("""
## Выбор датасета для дообучения

Для дообучения тональности используется датасет **`mteb/RuReviewsClassification`** — русскоязычные отзывы с метками negative / neutral / positive.

Для ключевых фраз и эмоций дообучение не требуется: модели уже обучены, мы их используем в zero-shot режиме.

Для демонстрации — небольшой набор примеров из `src.utils.data.sample_reviews()`.
"""),
        cell_md("""
## Метрики

**Тональность (дообучение):**
- **Accuracy** — доля верных предсказаний;
- **Macro F1** — среднее F1 по классам (учитывает дисбаланс).

**Ключевые фразы (zero-shot):**
- Качественная оценка — «релевантные / нет» на примерах;
- ROUGE (опционально) — если есть эталонная разметка.

**Эмоции:**
- Accuracy / Macro F1 — если есть разметка.
"""),
        cell_md("""
## Обзор пайплайна
'''
Отзыв → analyze_review() →
├── тональность (rubert-tiny2-sentiment)
├── эмоция (rubert-tiny2-emotion)
└── ключевые фразы (rut5-keyphrase / KeyBERT fallback)
'''

**Этапы проекта (соответствуют ноутбукам):**
1. `00_intro` — этот файл
2. `01_eda` — разведка данных
3. `02_baseline` — zero-shot инференс
4. `03_finetuning` — дообучение тональности
5. `04_multitask_pipeline` — сборка `analyze_review()`
6. `05_analysis_demo` — визуализация + Gradio
"""),
        cell_md("""
## Проверка окружения

Убедимся, что Colab/локальная среда видит GPU и все зависимости.
"""),
        cell_code("""
import sys
from pathlib import Path

# Чтобы импортировать пакет src/ из корня репозитория
sys.path.insert(0, str(Path.cwd().parent))

import torch
import transformers

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
"""),
    ]
    make_notebook(book / "00_intro.ipynb", cells)


# ----------------------------------------------------------------------
# 01_eda
# ----------------------------------------------------------------------
def build_01_eda(book: Path):
    cells = [
        cell_md("""
# 01. Разведка данных (EDA)

**Цель:** познакомиться с датасетом отзывов, проверить его качество
и понять, с чем предстоит работать моделям.

**Что делаем:**
- загружаем `mteb/RuReviewsClassification`;
- смотрим распределение классов;
- проверяем длины текстов;
- ищем дубликаты и пропуски.
"""),
        cell_md("""
## 1. Загрузка датасета

Используем `datasets.load_dataset` — библиотека Hugging Face сама скачает данные.
"""),
        cell_code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

from datasets import load_dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ds = load_dataset("mteb/RuReviewsClassification")
print(ds)
"""),
        cell_code("""
# Превращаем в DataFrame для удобства
train_df = ds["train"].to_pandas()
print("Размер train:", train_df.shape)
print("Колонки:", list(train_df.columns))
train_df.head()
"""),
        cell_md("""
## 2. Распределение классов

Смотрим, сбалансирован ли датасет — это влияет на выбор метрики
(при сильном дисбалансе accuracy обманчива, лучше смотреть на macro F1).
"""),
        cell_code("""
label_counts = train_df["label"].value_counts().sort_index()
print(label_counts)
print()
print("Доли:")
print((label_counts / label_counts.sum() * 100).round(2))

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(label_counts.index.astype(str), label_counts.values, color="steelblue")
ax.set_title("Распределение классов в train")
ax.set_xlabel("Класс")
ax.set_ylabel("Число примеров")
plt.tight_layout()
plt.show()
"""),
        cell_md("""
## 3. Длины текстов

Смотрим распределение длин отзывов в символах и словах — это важно
для понимания ограничений моделей (ruBERT-tiny2 принимает до 512 токенов).
"""),
        cell_code("""
text_col = "text"  # при необходимости замените на реальное имя колонки
lens_chars = train_df[text_col].astype(str).str.len()
lens_words = train_df[text_col].astype(str).str.split().str.len()

print("Символы — описание:")
print(lens_chars.describe().round(1))
print()
print("Слова — описание:")
print(lens_words.describe().round(1))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(lens_chars, bins=40, color="seagreen")
axes[0].set_title("Длины в символах")
axes[0].set_xlabel("символов")
axes[1].hist(lens_words, bins=40, color="mediumpurple")
axes[1].set_title("Длины в словах")
axes[1].set_xlabel("слов")
plt.tight_layout()
plt.show()
"""),
        cell_md("""
## 4. Sanity-checks

Проверяем на пропуски, дубликаты и пустые строки — стандартная гигиена данных.
"""),
        cell_code("""
print("Пропусков в тексте:", train_df[text_col].isna().sum())
print("Пустых строк:", (train_df[text_col].astype(str).str.strip() == "").sum())
print("Дубликатов текста:", train_df[text_col].duplicated().sum())

# Убираем дубликаты, если есть
before = len(train_df)
train_df = train_df.drop_duplicates(subset=[text_col]).reset_index(drop=True)
print(f"Удалено дубликатов: {before - len(train_df)}")
print(f"Итоговый размер: {len(train_df)}")
"""),
        cell_md("""
## 5. Примеры по классам

По одному-два примера на каждый класс — чтобы понимать, что за тексты
и насколько они «шумные».
"""),
        cell_code("""
for label in sorted(train_df["label"].unique()):
    print(f"\\n=== Класс {label} ===")
    examples = train_df[train_df["label"] == label][text_col].head(3).tolist()
    for ex in examples:
        print(" •", ex[:200], "..." if len(ex) > 200 else "")
"""),
        cell_md("""
## Выводы по EDA

После запуска ноутбука обратите внимание на:

- **Баланс классов** — если он сильный, ориентируемся на macro F1;
- **Длины текстов** — укладываются ли в 512 токенов;
- **Качество разметки** — есть ли явно ошибочные примеры;
- **Наличие дубликатов** — их количество и долю.
"""),
    ]
    make_notebook(book / "01_eda.ipynb", cells)


# ----------------------------------------------------------------------
# 02_baseline
# ----------------------------------------------------------------------
def build_02_baseline(book: Path):
    cells = [
        cell_md("""
# 02. Baseline: zero-shot инференс готовых моделей

**Цель:** оценить, что дают готовые модели Hugging Face **без дообучения**.
Это точка отсчёта — с ней будем сравнивать результат fine-tuning.

**Метрики:** accuracy и macro F1 для тональности.
"""),
        cell_md("""
## 1. Загрузка моделей

Используем модуль `src.models.loader` — он уже умеет:
- загружать три модели;
- автоматически выбирать устройство (GPU / CPU);
- делать fallback на KeyBERT, если ruT5-модель недоступна.
"""),
        cell_code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

from src.models import load_all_models

bundle = load_all_models()
print(bundle.describe())
"""),
        cell_md("""
## 2. Прогон на подвыборке

Чтобы не ждать долго, берём 300 случайных примеров из train.
Для финальной оценки можно прогнать весь датасет.
"""),
        cell_code("""
from datasets import load_dataset
import numpy as np

ds = load_dataset("mteb/RuReviewsClassification")
df = ds["train"].to_pandas()

text_col = "text"
label_col = "label"

# Подвыборка для скорости
sample = df.sample(n=300, random_state=42).reset_index(drop=True)
texts = sample[text_col].astype(str).tolist()
y_true = sample[label_col].astype(int).tolist()

print(f"Прогоняем {len(texts)} текстов через sentiment-пайплайн...")
preds = bundle.sentiment_pipe(texts, truncation=True, batch_size=32)
y_pred = [int(p["label"].split("_")[-1]) if p["label"].split("_")[-1].isdigit() else p["label"] for p in preds]
print("Готово.")
"""),
        cell_md("""
## 3. Метрики

Считаем accuracy и macro F1. Для меток — приводим к единому виду
(в зависимости от того, как называет классы модель).
"""),
        cell_code("""
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Проверим, какие метки возвращает модель
print("Пример предсказания:", preds[0])

# Пытаемся сопоставить метки модели с метками датасета
unique_model = sorted({str(p["label"]) for p in preds})
unique_true = sorted({str(y) for y in y_true})
print("Метки модели:", unique_model)
print("Метки датасета:", unique_true)
"""),
        cell_code("""
# Если метки совпали напрямую — считаем метрики.
# Если нет — сопоставим вручную (например, LABEL_0 -> 0).
try:
    y_pred_int = [int(str(p["label"]).split("_")[-1]) for p in preds]
    acc = accuracy_score(y_true, y_pred_int)
    f1 = f1_score(y_true, y_pred_int, average="macro")
    print(f"Accuracy: {acc:.3f}")
    print(f"Macro F1: {f1:.3f}")
    print()
    print(classification_report(y_true, y_pred_int, digits=3))
except Exception as e:
    print("Автоматическое сопоставление не сработало:", e)
    print("Нужно сопоставить метки вручную. Пример: LABEL_0 -> 0.")
"""),
        cell_md("""
## 4. Ключевые фразы: пример на 5 отзывах

Показываем, что генерирует `rut5-keyphrase` (или KeyBERT — в зависимости
от того, какой backend загрузился).
"""),
        cell_code("""
from src.pipeline import analyze_review

for text in texts[:5]:
    res = analyze_review(text, bundle)
    print(f"Текст: {text[:120]}...")
    print(f"  Тональность: {res['sentiment']} ({res['sentiment_score']})")
    print(f"  Эмоция: {res['emotion']} ({res['emotion_score']})")
    print(f"  Ключевые фразы: {res['keyphrases']}")
    print("-" * 60)
"""),
        cell_md("""
## Выводы

Baseline показывает, что дают готовые модели без адаптации.
Следующий ноутбук — **дообучение тональности** на `RuReviewsClassification`.

Сравнение результатов будет в ноутбуке `03_finetuning`.
"""),
    ]
    make_notebook(book / "02_baseline.ipynb", cells)


# ----------------------------------------------------------------------
# 03_finetuning
# ----------------------------------------------------------------------
def build_03_finetuning(book: Path):
    cells = [
        cell_md("""
# 03. Дообучение тональности

**Цель:** дообучить `rubert-tiny2` на `RuReviewsClassification`
и сравнить с zero-shot baseline.

**Модель:** `cointegrated/rubert-tiny2` (базовая) — дообучаем на классификацию 3 классов.

**Время:** ~1–2 минуты на T4 GPU.
"""),
        cell_md("""
## 1. Импорты и данные
"""),
        cell_code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
"""),
        cell_code("""
ds = load_dataset("mteb/RuReviewsClassification")
train_raw = ds["train"]
test_raw = ds["test"] if "test" in ds else ds["train"].select(range(500))

# Определим колонки
text_col = "text"
label_col = "label"

# Приведём к единому виду (убедимся, что label — int)
train_ds = train_raw.map(lambda x: {label_col: int(x[label_col])})
test_ds = test_raw.map(lambda x: {label_col: int(x[label_col])})

print("Train:", len(train_ds), "Test:", len(test_ds))
print("Классы:", sorted(set(train_ds[label_col])))
"""),
        cell_md("""
## 2. Токенизация

Токенизируем тексты (max_length = 256 — хватает для отзывов).
"""),
        cell_code("""
from transformers import AutoTokenizer

MODEL_NAME = "cointegrated/rubert-tiny2"
tok = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tok(batch[text_col], padding="max_length", truncation=True, max_length=256)

train_tok = train_ds.map(tokenize, batched=True)
test_tok = test_ds.map(tokenize, batched=True)

train_tok.set_format("torch", columns=["input_ids", "attention_mask", "token_type_ids", label_col])
test_tok.set_format("torch", columns=["input_ids", "attention_mask", "token_type_ids", label_col])

print(train_tok)
"""),
        cell_md("""
## 3. Модель и обучение

Используем стандартный `Trainer` из `transformers`.
"""),
        cell_code("""
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer

num_labels = len(set(train_ds[label_col]))
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }

args = TrainingArguments(
    output_dir="logs/finetune-sentiment",
    num_train_epochs=2,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    learning_rate=2e-5,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=50,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=test_tok,
    compute_metrics=compute_metrics,
)

trainer.train()
"""),
        cell_md("""
## 4. Оценка и сравнение с baseline

Смотрим итоговые метрики на тесте и сравниваем с результатом из `02_baseline`.
"""),
        cell_code("""
metrics = trainer.evaluate()
print("Метрики на тесте:")
for k, v in metrics.items():
    print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
"""),
        cell_code("""
# Сохраняем модель
trainer.save_model("logs/finetune-sentiment")
tok.save_pretrained("logs/finetune-sentiment")
print("Модель сохранена в logs/finetune-sentiment/")
"""),
        cell_md("""
## Выводы

Сравните **accuracy** и **macro F1** с baseline из предыдущего ноутбука.
Типичный прирост от дообучения — 5–15 п.п. в зависимости от датасета.

Сохраните результаты в `PROJECT_STATUS.md` (раздел «Результаты по этапам»).
"""),
    ]
    make_notebook(book / "03_finetuning.ipynb", cells)


# ----------------------------------------------------------------------
# 04_multitask_pipeline
# ----------------------------------------------------------------------
def build_04_pipeline(book: Path):
    cells = [
        cell_md("""
# 04. Сборка многозадачного пайплайна

**Цель:** собрать все три модели в одну функцию `analyze_review(text, bundle)`
и продемонстрировать работу на примерах.

Функция уже реализована в `src.pipeline.analyze` — здесь мы её используем.
"""),
        cell_md("""
## 1. Загрузка моделей и примеры
"""),
        cell_code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

from src.models import load_all_models
from src.pipeline import analyze_review, analyze_batch
from src.utils import sample_reviews

bundle = load_all_models()
print(bundle.describe())

reviews = sample_reviews()
print(f"\\nДемо-набор: {len(reviews)} отзывов")
"""),
        cell_md("""
## 2. Прогон через `analyze_review`

Один отзыв — один вызов. Возвращает словарь с полями:
`text`, `sentiment`, `sentiment_score`, `emotion`, `emotion_score`, `keyphrases`.
"""),
        cell_code("""
for r in reviews:
    res = analyze_review(r, bundle)
    print(f"Текст:           {res['text']}")
    print(f"  Тональность:   {res['sentiment']} ({res['sentiment_score']})")
    print(f"  Эмоция:        {res['emotion']} ({res['emotion_score']})")
    print(f"  Ключевые фразы: {res['keyphrases']}")
    print("-" * 70)
"""),
        cell_md("""
## 3. Батч-обработка и сохранение результатов

`analyze_batch` прогоняет список текстов и возвращает список словарей.
Результаты сохраняем в CSV через `src.utils.save_results`.
"""),
        cell_code("""
from src.utils import save_results
import pandas as pd

results = analyze_batch(reviews, bundle)
df = save_results(results, "logs/review_analysis.csv")
print(f"Сохранено {len(df)} строк в logs/review_analysis.csv")
df
"""),
        cell_md("""
## Выводы

Пайплайн собран: один вызов `analyze_review(text, bundle)` возвращает
все три слоя информации. На следующем шаге — визуализация и Gradio-демо.
"""),
    ]
    make_notebook(book / "04_multitask_pipeline.ipynb", cells)


# ----------------------------------------------------------------------
# 05_analysis_demo
# ----------------------------------------------------------------------
def build_05_demo(book: Path):
    cells = [
        cell_md("""
# 05. Анализ и интерактивное демо

**Цель:** визуализировать результаты пайплайна и собрать интерактивное
демо на Gradio — чтобы можно было загрузить свой отзыв и получить
все три слоя информации.

**Что делаем:**
1. Загружаем результаты из `logs/review_analysis.csv`;
2. Строим графики распределения тональностей и эмоций;
3. Собираем Gradio-приложение.
"""),
        cell_md("""
## 1. Загрузка результатов
"""),
        cell_code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("logs/review_analysis.csv")
print(f"Строк: {len(df)}")
df.head()
"""),
        cell_md("""
## 2. Визуализация

Строим распределение тональностей и эмоций. На демо-наборе из 4 отзывов
это малоинформативно, но на реальных сотнях отзывов — полноценный дашборд.
"""),
        cell_code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sent_counts = df["sentiment"].value_counts()
axes[0].bar(sent_counts.index, sent_counts.values, color="steelblue")
axes[0].set_title("Распределение тональностей")
axes[0].set_ylabel("Число отзывов")

emo_counts = df["emotion"].value_counts()
axes[1].bar(emo_counts.index, emo_counts.values, color="mediumpurple")
axes[1].set_title("Распределение эмоций")

plt.tight_layout()
plt.show()
"""),
        cell_md("""
## 3. Gradio-демо

Интерактивный интерфейс: вводите текст отзыва → получаете три выхода.
Запускается прямо в ноутбуке (или в Colab — там появится публичная ссылка).
"""),
        cell_code("""
import gradio as gr
from src.models import load_all_models
from src.pipeline import analyze_review

bundle = load_all_models()

def analyze_ui(text):
    if not text.strip():
        return "—", "—", "—"
    res = analyze_review(text, bundle)
    return (
        f"{res['sentiment']} ({res['sentiment_score']})",
        f"{res['emotion']} ({res['emotion_score']})",
        res["keyphrases"] or "—",
    )

demo = gr.Interface(
    fn=analyze_ui,
    inputs=gr.Textbox(label="Текст отзыва", lines=4),
    outputs=[
        gr.Textbox(label="Тональность"),
        gr.Textbox(label="Эмоция"),
        gr.Textbox(label="Ключевые фразы"),
    ],
    title="Многозадачный анализ отзывов",
    description="Введите текст отзыва — получите тональность, эмоцию и ключевые фразы.",
)

demo.launch(share=True)
"""),
        cell_md("""
## Выводы

Gradio-демо работает локально и в Colab. Для публичной ссылки
используйте `share=True` (в Colab) — Gradio сгенерирует временный URL.

После запуска этого ноутбука проект можно считать завершённым:
- есть модульный код в `src/`,
- есть 6 ноутбуков с описанием этапов,
- есть интерактивное демо.

**Следующий шаг:** собрать Jupyter Book (этап 5) и опубликовать на GitHub Pages (этап 6).
"""),
    ]
    make_notebook(book / "05_analysis_demo.ipynb", cells)


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    book = repo_root / "book"
    book.mkdir(exist_ok=True)
    build_00_intro(book)
    build_01_eda(book)
    build_02_baseline(book)
    build_03_finetuning(book)
    build_04_pipeline(book)
    build_05_demo(book)
    print("\\nВсе 6 ноутбуков созданы.")