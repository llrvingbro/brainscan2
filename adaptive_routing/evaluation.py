import re
from decimal import Decimal, InvalidOperation
from typing import Dict, Optional

_NUMBER_PATTERN = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_TURN_MARKERS = [
    "\nHuman:",
    "\nUser:",
    "\nAssistant:",
    "Human:",
    "User:",
    "Assistant:",
    "<|im_end|>",
    "<|endoftext|>",
]
_ANSWER_PATTERNS = [
    re.compile(
        r"(?:final answer(?: is)?|answer(?: is)?|therefore|thus)\D*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)",
        re.IGNORECASE,
    ),
]


def normalize_text_answer(text: str) -> str:
    return _WHITESPACE_PATTERN.sub(" ", text.strip().lower())


def clean_generated_answer(text: str) -> str:
    cleaned = text.strip()
    for marker in _TURN_MARKERS:
        index = cleaned.find(marker)
        if index != -1:
            cleaned = cleaned[:index]
    return cleaned.strip()


def extract_last_number(text: str) -> Optional[str]:
    cleaned = clean_generated_answer(text)
    for pattern in _ANSWER_PATTERNS:
        matches = pattern.findall(cleaned)
        if matches:
            return matches[-1].replace(",", "")

    matches = _NUMBER_PATTERN.findall(cleaned)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def _to_decimal(value: str) -> Optional[Decimal]:
    try:
        return Decimal(str(value).strip().replace(",", ""))
    except (InvalidOperation, AttributeError):
        return None


def judge_completion(
    answer_text: str,
    expected_answer: str,
    answer_type: str = "number",
    tolerance: Optional[float] = None,
) -> Dict[str, object]:
    normalized_type = (answer_type or "number").strip().lower()
    cleaned_answer = clean_generated_answer(answer_text)
    result: Dict[str, object] = {
        "model_answer": answer_text,
        "cleaned_model_answer": cleaned_answer,
        "expected_answer": str(expected_answer),
        "answer_type": normalized_type,
        "predicted_answer": None,
        "is_correct": False,
        "judge_reason": "not_evaluated",
    }

    if normalized_type == "number":
        predicted = extract_last_number(cleaned_answer)
        result["predicted_answer"] = predicted
        if predicted is None:
            result["judge_reason"] = "no_number_found"
            return result

        predicted_decimal = _to_decimal(predicted)
        expected_decimal = _to_decimal(str(expected_answer))
        if predicted_decimal is None or expected_decimal is None:
            result["judge_reason"] = "invalid_numeric_parse"
            return result

        margin = Decimal(str(tolerance)) if tolerance is not None else Decimal("0")
        delta = abs(predicted_decimal - expected_decimal)
        result["is_correct"] = delta <= margin
        result["judge_reason"] = "matched" if result["is_correct"] else "mismatched_number"
        return result

    predicted_text = normalize_text_answer(cleaned_answer)
    expected_text = normalize_text_answer(str(expected_answer))
    result["predicted_answer"] = predicted_text
    result["is_correct"] = predicted_text == expected_text
    result["judge_reason"] = "matched" if result["is_correct"] else "mismatched_text"
    return result
