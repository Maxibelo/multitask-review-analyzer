"""Загрузка предобученных моделей Hugging Face."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    pipeline,
)

logger = logging.getLogger(__name__)

SENTIMENT_MODEL = "seara/rubert-tiny2-russian-sentiment"
EMOTION_MODEL = "cointegrated/rubert-tiny2-cedr-emotion-detection"
KEYPHRASE_MODEL = "denis-gordeev/rut5-keyphrase"
KEYBERT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


@dataclass
class ModelBundle:
    """Контейнер со всеми моделями и служебной информацией."""

    sentiment_pipe: Any
    emotion_pipe: Any
    key_tok: Optional[Any] = None
    key_mdl: Optional[Any] = None
    keybert_model: Optional[Any] = None
    device: str = "cpu"
    keyphrase_backend: str = "rut5"  # "rut5" | "keybert" | "none"

    def describe(self) -> str:
        return (
            f"ModelBundle(device={self.device}, "
            f"keyphrase_backend={self.keyphrase_backend})"
        )


def _is_cuda() -> bool:
    return torch.cuda.is_available()


def _device_index() -> int:
    return 0 if _is_cuda() else -1


def _device_str() -> str:
    return "cuda" if _is_cuda() else "cpu"


def load_sentiment_model(model_name: str = SENTIMENT_MODEL):
    """Пайплайн тональности (negative / neutral / positive)."""
    return pipeline("text-classification", model=model_name, device=_device_index())


def load_emotion_model(model_name: str = EMOTION_MODEL):
    """Пайплайн эмоций (joy / sadness / anger / surprise / fear / no_emotion)."""
    return pipeline("text-classification", model=model_name, device=_device_index())


def load_keyphrase_model(model_name: str = KEYPHRASE_MODEL):
    """Seq2seq-модель для извлечения ключевых фраз. Возвращает (tokenizer, model)."""
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    if _is_cuda():
        mdl = mdl.to("cuda")
    return tok, mdl


def _try_load_rut5():
    """Пытается загрузить ruT5-keyphrase; возвращает (tok, mdl) или (None, None)."""
    try:
        tok, mdl = load_keyphrase_model()
        logger.info("ruT5-keyphrase загружена: %s", KEYPHRASE_MODEL)
        return tok, mdl
    except Exception as e:  # noqa: BLE001
        logger.warning("Не удалось загрузить %s: %s", KEYPHRASE_MODEL, e)
        return None, None


def _try_load_keybert(model_name: str = KEYBERT_MODEL):
    """Fallback: KeyBERT на многоязычных эмбеддингах."""
    try:
        from keybert import KeyBERT  # ленивый импорт
        return KeyBERT(model=model_name)
    except ImportError:
        logger.warning("keybert не установлен — fallback недоступен")
        return None
    except Exception as e:  # noqa: BLE001
        logger.warning("Не удалось загрузить KeyBERT: %s", e)
        return None


def load_all_models(use_keybert_fallback: bool = True) -> ModelBundle:
    """
    Загружает все три модели.

    Если ruT5-keyphrase недоступна и ``use_keybert_fallback=True`` — используется
    KeyBERT как запасной вариант. Если и он недоступен — ключевые фразы
    возвращаться не будут (``keyphrase_backend='none'``).
    """
    device = _device_str()
    logger.info("Загрузка моделей на %s...", device)

    sentiment_pipe = load_sentiment_model()
    emotion_pipe = load_emotion_model()

    key_tok, key_mdl = _try_load_rut5()
    keybert_model = None
    backend = "none"

    if key_mdl is not None:
        backend = "rut5"
    elif use_keybert_fallback:
        keybert_model = _try_load_keybert()
        if keybert_model is not None:
            backend = "keybert"

    bundle = ModelBundle(
        sentiment_pipe=sentiment_pipe,
        emotion_pipe=emotion_pipe,
        key_tok=key_tok,
        key_mdl=key_mdl,
        keybert_model=keybert_model,
        device=device,
        keyphrase_backend=backend,
    )
    logger.info("Готово: %s", bundle.describe())
    return bundle