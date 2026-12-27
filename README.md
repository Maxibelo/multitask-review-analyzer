# Многозадачный анализ отзывов на русском языке

[![Deploy Jupyter Book](https://github.com/Maxibelo/multitask-review-analyzer/actions/workflows/deploy-book.yml/badge.svg)](https://github.com/Maxibelo/multitask-review-analyzer/actions/workflows/deploy-book.yml)

> ⚠️ **Дисклеймер:** это учебный проект, созданный для отработки практических навыков работы с предобученными моделями Hugging Face. Он не предназначен для продакшн-использования без дополнительной валидации и настройки.

**Задача:** из одного текста отзыва извлекать сразу несколько слоёв информации —
тональность, эмоциональную окраску и ключевые фразы.

**Практическая ценность:** автоматический мониторинг обратной связи, сортировка
отзывов по проблемным темам, выделение негатива на ранних этапах.

---

## 📚 Ссылки

- 📓 **Интерактивная документация (Jupyter Book):** [maxibelo.github.io/multitask-review-analyzer](https://maxibelo.github.io/multitask-review-analyzer/)
- 💻 **GitHub:** [github.com/Maxibelo/multitask-review-analyzer](https://github.com/Maxibelo/multitask-review-analyzer)
- 🚀 **Colab-демо:** [открыть в Colab](https://colab.research.google.com/github/Maxibelo/multitask-review-analyzer/blob/main/colab_demo.ipynb)

---

## 🧩 Что делает проект

На вход подаётся текст отзыва (например, о товаре или фильме). Пайплайн возвращает:

| Слой | Модель | Задача |
|---|---|---|
| Тональность | `seara/rubert-tiny2-russian-sentiment` | negative / neutral / positive |
| Эмоции | `cointegrated/rubert-tiny2-cedr-emotion-detection` | joy / sadness / anger / surprise / fear / no_emotion |
| Ключевые фразы | `denis-gordeev/rut5-keyphrase` (fallback: KeyBERT) | список значимых фрагментов |

**Почему именно эти модели:**
- `rubert-tiny2` — лёгкая (29M параметров) и быстрая, отлично работает на CPU;
- `rut5-keyphrase` — специализирована под русскоязычные тексты, генерирует осмысленные ключевые фразы;
- если ruT5-модель недоступна, `src/models/loader.py` автоматически переключается на **KeyBERT** (`paraphrase-multilingual-MiniLM-L12-v2`);
- все модели доступны на Hugging Face и не требуют обучения с нуля.

---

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
│   ├── _config.yml                # конфигурация Jupyter Book
│   ├── _toc.yml                   # оглавление
│   ├── _static/
│   └── figures/
├── src/                           # переиспользуемый код
│   ├── models/loader.py           # загрузка моделей + fallback на KeyBERT
│   ├── pipeline/analyze.py        # analyze_review(), analyze_batch()
│   └── utils/data.py              # загрузка/сохранение данных
├── scripts/
│   └── make_notebooks.py          # генератор ноутбуков
├── logs/                          # результаты инференса и метрики
├── .github/workflows/
│   └── deploy-book.yml            # CI/CD: сборка Jupyter Book → GitHub Pages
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
| Multitask pipeline | _TBD_ | _TBD_ | ✅ |

> **TBD** = to be determined — заполним после прогона ноутбуков.

---

## 🚀 Локальный запуск

```bash
# 1. Клонировать репозиторий
git clone https://github.com/Maxibelo/multitask-review-analyzer.git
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
```

Открыть локально собранную книгу: `book/_build/html/index.html`.

---

## 🧪 Пример использования

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

from src.models import load_all_models
from src.pipeline import analyze_review

bundle = load_all_models()
result = analyze_review("Отличный товар, доставка быстрая!", bundle)
print(result)
```

Вывод:

```python
{
    'text': 'Отличный товар, доставка быстрая!',
    'sentiment': 'positive',
    'sentiment_score': 0.98,
    'emotion': 'joy',
    'emotion_score': 0.87,
    'keyphrases': 'отличный товар, быстрая доставка'
}
```

---

## 🛠️ Технологии

- **PyTorch + Hugging Face Transformers** — модели и инференс
- **Datasets** — загрузка `RuReviewsClassification`
- **scikit-learn** — метрики (accuracy, macro F1)
- **matplotlib** — визуализация
- **Gradio** — интерактивное демо
- **Jupyter Book** — генерация интерактивной документации
- **GitHub Actions** — автодеплой на GitHub Pages

---

## 📝 Лицензия

MIT — см. файл [LICENSE](LICENSE).

---

## 👤 Автор

**Maxibelo** — 2026