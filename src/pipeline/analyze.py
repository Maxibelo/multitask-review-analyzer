"""Многозадачный анализ отзыва: тональность + эмоции + ключевые фразы."""

from __future__ import annotations

from typing import Any, Dict, List

import torch

from src.models.loader import ModelBundle


def _extract_keyphrases(text: str, bundle: ModelBundle) -> str:
    """Извлекает ключевые фразы через ruT5 или KeyBERT."""
    if bundle.key_mdl is not None and bundle.key_tok is not None:
        inp = bundle.key_tok("keyphrase: " + text, return_tensors="pt")
        if bundle.device == "cuda":
            inp = {k: v.to("cuda") for k, v in inp.items()}
        out = bundle.key_mdl.generate(
            **inp,
            max_new_tokens=64,
            num_beams=4,
            no_repeat_ngram_size=3,
        )
        return bundle.key_tok.decode(out[0], skip_special_tokens=True)

    if bundle.keybert_model is not None:
        kws = bundle.keybert_model.extract_keywords(
            text, keyphrase_ngram_range=(1, 2), top_n=5
        )
        return ", ".join(k for k, _ in kws)

    return ""


def analyze_review(text: str, bundle: ModelBundle) -> Dict[str, Any]:
    """
    Анализирует один отзыв.

    Параметры
    ---------
    text : str
        Текст отзыва на русском языке.
    bundle : ModelBundle
        Загруженные модели (см. ``src.models.loader.load_all_models``).

    Возвращает
    ----------
    dict с ключами: text, sentiment, sentiment_score, emotion,
    emotion_score, keyphrases.
    """
    sent = bundle.sentiment_pipe(text)[0]
    emo = bundle.emotion_pipe(text)[0]
    kp = _extract_keyphrases(text, bundle)

    return {
        "text": text,
        "sentiment": sent["label"],
        "sentiment_score": round(float(sent["score"]), 3),
        "emotion": emo["label"],
        "emotion_score": round(float(emo["score"]), 3),
        "keyphrases": kp,
    }


def analyze_batch(texts: List[str], bundle: ModelBundle) -> List[Dict[str, Any]]:
    """Прогоняет список отзывов через ``analyze_review``."""
    return [analyze_review(t, bundle) for t in texts]