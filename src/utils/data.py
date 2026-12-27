"""Работа с данными отзывов."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def load_reviews(csv_path: str | Path, text_col: str = "text") -> List[str]:
    """
    Загружает тексты отзывов из CSV.

    Ожидается колонка ``text`` (или указанная в ``text_col``).
    """
    df = pd.read_csv(csv_path)
    if text_col not in df.columns:
        raise ValueError(
            f"В файле нет колонки '{text_col}'. Доступные: {list(df.columns)}"
        )
    return df[text_col].astype(str).tolist()


def save_results(
    results: List[Dict[str, Any]],
    path: str | Path = "logs/review_analysis.csv",
) -> pd.DataFrame:
    """Сохраняет результаты анализа в CSV и возвращает DataFrame."""
    df = pd.DataFrame(results)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def sample_reviews() -> List[str]:
    """Демонстрационный набор отзывов (4 типа)."""
    return [
        "Отличный товар, доставка быстрая, но упаковка помятая.",
        "Ужасное качество, вернул через день. Поддержка не отвечает.",
        "Нормально, ничего особенного. Цена средняя.",
        "Восторг! Лучшая покупка за год, рекомендую всем друзьям.",
    ]