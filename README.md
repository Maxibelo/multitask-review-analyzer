# Многозадачный анализ отзывов на русском языке

> ⚠️ **Дисклеймер:** это учебный проект, созданный для отработки практических навыков работы с предобученными моделями Hugging Face. Он не предназначен для продакшн-использования без дополнительной валидации и настройки.

**Задача:** из одного текста отзыва извлекать сразу несколько слоёв информации —
тональность, эмоциональную окраску и ключевые фразы.

**Практическая ценность:** автоматический мониторинг обратной связи, сортировка
отзывов по проблемным темам, выделение негатива на ранних этапах.

---

## 📚 Ссылки

- 📓 **Интерактивная документация (Jupyter Book):** `https://[ваш-логин].github.io/multitask-review-analyzer/`
- 🚀 **Colab-демо:** *(будет добавлено на этапе 5)*
- 💻 **GitHub:** `https://github.com/Maxibelo/multitask-review-analyzer`

---

## 🧩 Что делает проект

На вход подаётся текст отзыва (например, о товаре или фильме). Пайплайн возвращает:

| Слой | Модель | Задача |
|---|---|---|
| Тональность | `seara/rubert-tiny2-russian-sentiment` | negative / neutral / positive |
| Эмоции | `cointegrated/rubert-tiny2-cedr-emotion-detection` | joy / sadness / anger / surprise / fear / no_emotion |
| Ключевые фразы | `denis-gordeev/rut5-keyphrase` | список значимых фрагментов |

**Почему именно эти модели:**
- `rubert-tiny2` — лёгкая (29M параметров) и быстрая, отлично работает на CPU;
- `rut5-keyphrase` — специализирована под русскоязычные тексты, генерирует осмысленные ключевые фразы;
- все три доступны на Hugging Face и не требуют обучения с нуля.

---

## 🗂️ Структура репозитория

## 🗂️ Структура репозитория

```
multitask-review-analyzer/
├── book/                          # ноутбуки — этапы проекта (Jupyter Book)
│   ├── 00_intro.ipynb             # постановка задачи и обоснование выбора
│   ├── 01_eda.ipynb               # разведка данных
│   ├── 02_baseline.ipynb          # zero-shot инференс
│   ├── 03_finetuning.ipynb        # дообучение тональности
│   ├── 04_multitask_pipeline.ipynb # сборка analyze_review()
│   ├── 05_analysis_demo.ipynb     # визуализация + Gradio
│   ├── _static/
│   └── figures/
├── src/                           # переиспользуемый код
│   ├── models/loader.py           # загрузка моделей
│   ├── pipeline/analyze.py        # analyze_review()
│   └── utils/data.py              # подготовка данных
├── logs/                          # результаты инференса и метрики
├── _config.yml                    # конфигурация Jupyter Book
├── _toc.yml                       # оглавление
├── requirements.txt
├── .gitignore
├── LICENSE
├── PROJECT_STATUS.md              # прогресс и результаты этапов
└── README.md
```
---

## 📊 Результаты по этапам

Заполняется по мере прохождения ноутбуков (`book/02_baseline` → `book/03_finetuning`).

| Этап | Accuracy (sentiment) | Macro F1 | Статус |
|---|---|---|---|
| Baseline (zero-shot) | _TBD_ | _TBD_ | ⏳ |
| Finetuning | _TBD_ | _TBD_ | ⏳ |
| Multitask pipeline | _TBD_ | _TBD_ | ⏳ |

> **TBD** = to be determined — заполним на этапе 4, когда прогоним ноутбуки.

---

## 🚀 Локальный запуск

```bash
# 1. Клонировать репозиторий
git clone https://github.com/[ваш-логин]/multitask-review-analyzer.git
cd multitask-review-analyzer

# 2. Создать виртуальное окружение (рекомендуется)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Установить зависимости
pip install -r requirements.txt

# 4. Собрать Jupyter Book (опционально)
jupyter-book build book/
