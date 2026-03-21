from __future__ import annotations

import re
from typing import Any

LABEL_TEXT = {
    0: "negative",
    1: "positive",
}

VALID_LABELS = tuple(LABEL_TEXT.values())

SYSTEM_PROMPT = (
    "You are a careful sentiment classification assistant. "
    "Return exactly one word: positive or negative."
)


def build_prompt(
    review_text: str,
    tokenizer: Any | None = None,
    use_chat_template: bool = False,
) -> str:
    review_text = review_text.strip()
    user_prompt = (
        "Classify the sentiment of the following movie review.\n"
        "Return exactly one word: positive or negative.\n\n"
        f"Review: {review_text}\n\n"
        "Sentiment:"
    )

    if use_chat_template and tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return user_prompt

    return user_prompt


def extract_label_from_generation(text: str) -> str:
    normalized = re.sub(r"[^a-z]+", " ", text.lower()).strip()
    for label in VALID_LABELS:
        if normalized.startswith(label):
            return label
    for label in VALID_LABELS:
        if label in normalized.split():
            return label
    for label in VALID_LABELS:
        if label in normalized:
            return label
    return "unknown"
