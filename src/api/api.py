import os
import re
from functools import lru_cache

if os.getenv("AMSA_ALLOW_MODEL_DOWNLOAD") != "1":
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

BASE_MODEL = "FacebookAI/xlm-roberta-base"
ADAPTER_MODEL = "osamanaguib/trilingual-sentiment-lora"

label_map = {
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive"
}


@lru_cache(maxsize=1)
def get_sentiment_pipeline():
    """Load the Hugging Face model when available.

    The old code pointed to one exact cache snapshot, which breaks whenever
    the project is moved to another Windows user or machine.
    """
    try:
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
    except Exception:
        return None

    # Runtime analysis should never block while Hugging Face tries to download
    # model files. The app works offline through the rule-based fallback, and a
    # local cached model is used when present. Set AMSA_ALLOW_MODEL_DOWNLOAD=1
    # only when you intentionally want to download/update the model cache.
    allow_download = os.getenv("AMSA_ALLOW_MODEL_DOWNLOAD") == "1"
    offline = (
        not allow_download
        or os.getenv("TRANSFORMERS_OFFLINE") == "1"
        or os.getenv("HF_HUB_OFFLINE") == "1"
    )

    try:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=offline)
        base_model = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL,
            num_labels=3,
            local_files_only=offline,
        )
        model = PeftModel.from_pretrained(base_model, ADAPTER_MODEL, local_files_only=offline)
        model.eval()
    except Exception:
        return None

    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        return_all_scores=True,
    )


def _rule_based_scores(text: str) -> dict:
    lower_text = text.lower()
    words = set(re.findall(r"[\w\u0600-\u06FF']+", lower_text))
    positive_words = {
        "good", "great", "excellent", "love", "amazing", "happy", "awesome", "wonderful", "nice", "like",
        "bon", "genial", "excellent", "aime", "heureux", "incroyable", "agreable", "super",
        "\u062c\u064a\u062f", "\u0631\u0627\u0626\u0639", "\u0645\u0645\u062a\u0627\u0632",
        "\u0627\u062d\u0628", "\u0633\u0639\u064a\u062f", "\u062c\u0645\u064a\u0644", "\u0645\u0630\u0647\u0644",
    }
    negative_words = {
        "bad", "terrible", "awful", "hate", "sad", "horrible", "worst", "disappoint", "poor", "angry",
        "mauvais", "affreux", "deteste", "triste", "pire", "decevant", "pauvre",
        "\u0633\u064a\u0621", "\u0641\u0638\u064a\u0639", "\u0643\u0631\u064a\u0647",
        "\u0627\u0643\u0631\u0647", "\u062d\u0632\u064a\u0646", "\u0627\u0633\u0648\u0623", "\u0645\u062e\u064a\u0628",
    }

    positive = sum(1 for word in words if word in positive_words)
    negative = sum(1 for word in words if word in negative_words)

    if positive == negative:
        return {"negative": 0.2, "neutral": 0.6, "positive": 0.2}
    if positive > negative:
        confidence = min(0.9, 0.55 + (positive - negative) * 0.12)
        return {"negative": round((1 - confidence) / 2, 4), "neutral": round((1 - confidence) / 2, 4), "positive": round(confidence, 4)}

    confidence = min(0.9, 0.55 + (negative - positive) * 0.12)
    return {"negative": round(confidence, 4), "neutral": round((1 - confidence) / 2, 4), "positive": round((1 - confidence) / 2, 4)}


def _fallback_sentiment(text: str):
    scores = _rule_based_scores(text)
    sentiment = max(scores, key=scores.get)
    return {
        "input": text,
        "sentiment": sentiment,
        "scores": scores,
    }


def _unwrap_pipeline_result(raw_result) -> list[dict]:
    """Normalize transformers pipeline output across library versions."""
    if isinstance(raw_result, dict):
        return [raw_result]
    if not isinstance(raw_result, list):
        return []
    if raw_result and isinstance(raw_result[0], list):
        return raw_result[0]
    if raw_result and isinstance(raw_result[0], dict):
        return raw_result
    return []


def _normalize_model_scores(result: list[dict]) -> dict:
    scores = {
        label_map.get(row["label"], row["label"]).lower(): round(float(row["score"]), 4)
        for row in result
        if isinstance(row, dict) and "label" in row and "score" in row
    }
    return {
        "negative": scores.get("negative", 0.0),
        "neutral": scores.get("neutral", 0.0),
        "positive": scores.get("positive", 0.0),
    }


def analyze_sentiment(text: str):
    """Takes a text input and returns predicted sentiment and scores."""
    sentiment_pipeline = get_sentiment_pipeline()
    if sentiment_pipeline is None:
        return _fallback_sentiment(text)

    try:
        result = _unwrap_pipeline_result(sentiment_pipeline(text))
    except Exception:
        return _fallback_sentiment(text)

    scores = _normalize_model_scores(result)
    if not any(scores.values()):
        return _fallback_sentiment(text)
    sentiment = max(scores, key=scores.get)
    return {
        "input": text,
        "sentiment": sentiment,
        "scores": scores,
    }
