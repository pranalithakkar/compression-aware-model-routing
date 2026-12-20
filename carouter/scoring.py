"""Deterministic answer scoring for GSM8K, MMLU and NQ-Open."""
import re
import string
from decimal import Decimal

_MARKER = re.compile(r"\bfinal\s+answer\s*:\s*", re.I)
_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"


def clean(text):
    return text.strip().replace("**", "").replace("`", "").replace("−", "-")


def candidate(response, multiline=False):
    text = clean(response)
    matches = list(_MARKER.finditer(text))
    if matches:
        tail = text[matches[-1].end():].strip()
        return (tail if multiline else tail.splitlines()[0].strip()) if tail else "", "final_marker"
    return text, "direct"


def extract_number(text):
    text = text.strip()
    text = re.sub(r"^(?:the\s+answer\s+is|answer\s*:)\s*", "", text, flags=re.I)
    text = text.strip().rstrip(".! ")
    box = re.fullmatch(r"\$?\\boxed\{([^{}]+)\}\$?", text)
    if box:
        text = box.group(1).strip()
    match = re.fullmatch(r"\$?\s*(" + _NUMBER + r")\s*\$?", text)
    if not match:
        return None
    return Decimal(match.group(1).replace(",", ""))


_NUM_IN_TEXT = re.compile(r"(?<![\w.])(" + _NUMBER + r")(?!\w)")
_BOXED = re.compile(r"\\boxed\{([^{}]+)\}")


def _numbers(text):
    values = []
    for m in _NUM_IN_TEXT.finditer(text):
        value = Decimal(m.group(1).replace(",", ""))
        if value not in values:
            values.append(value)
    return values


def extract_number_lenient(text, question=""):
    """Fallback for a final-answer line written as a sentence ("Final answer: Tom has 38 photos.").

    Accept the line only when it names exactly one number, or exactly one number
    that is not already given in the question (restated givens such as "in 6 days").
    Anything else stays unparsed, so "120 or 110" is still ambiguous.
    """
    values = _numbers(text)
    if len(values) > 1 and question:
        given = set(_numbers(clean(question)))
        values = [v for v in values if v not in given]
    return values[0] if len(values) == 1 else None


def extract_choice(text):
    text = re.sub(r"^(?:the\s+answer\s+is|answer\s*:|option\s+)\s*", "", text.strip(), flags=re.I)
    match = re.fullmatch(r"\(?([ABCD])\)?[.!]?", text.strip(), re.I)
    return match.group(1).upper() if match else None


def normalize_nq(text):
    text = clean(text).lower()
    # Preserve numeric signs and decimal points while removing other punctuation.
    text = "".join(
        char for i, char in enumerate(text)
        if char not in string.punctuation
        or (char in "+-" and i + 1 < len(text) and text[i + 1].isdigit())
        or (char == "." and i > 0 and i + 1 < len(text)
            and text[i - 1].isdigit() and text[i + 1].isdigit())
    )
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def score_response(record, response):
    """Return JSON-serializable score; response must contain generated text only."""
    if not isinstance(response, str):
        raise TypeError("response must be generated text, not an inference error")
    dataset = record["dataset"]
    reference = record["reference"]
    text, source = candidate(response, multiline=(dataset == "nq"))
    if dataset == "gsm8k":
        expected = Decimal(str(reference).replace(",", ""))
        if not expected.is_finite():
            raise ValueError("Non-finite GSM8K reference")
        parsed = extract_number(text)
        # Accept an explicit boxed or GSM8K-delimited final line, not arbitrary numbers.
        if parsed is None and source == "direct" and text:
            last = text.splitlines()[-1].strip()
            if last.startswith("####"):
                parsed = extract_number(last[4:])
            elif re.match(r"^\$?\\boxed\{", last):
                parsed = extract_number(last)
            if parsed is not None:
                source = "explicit_final_line"
        if parsed is None and source == "final_marker" and text:
            parsed = extract_number_lenient(text, record.get("question", ""))
            if parsed is not None:
                source = "final_marker_sentence"
        if parsed is None:
            # Only an unambiguous box counts: every \boxed{} must hold the same number.
            boxed = {extract_number(b) for b in _BOXED.findall(clean(response))}
            if len(boxed) == 1 and None not in boxed:
                parsed = boxed.pop()
                source = "single_boxed"
        correct = parsed is not None and parsed == expected
        extracted = str(parsed) if parsed is not None else None
    elif dataset == "mmlu":
        if reference not in {"A", "B", "C", "D"}:
            raise ValueError("Invalid MMLU reference")
        extracted = extract_choice(text)
        correct = extracted == reference
    elif dataset == "nq":
        if not isinstance(reference, list) or not reference or not all(isinstance(a, str) and a.strip() for a in reference):
            raise ValueError("NQ reference must be a nonempty list of answers")
        normalized = normalize_nq(text)
        extracted = normalized or None
        correct = extracted is not None and extracted in {normalize_nq(a) for a in reference}
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return {"correct": bool(correct), "extracted_answer": extracted,
            "parse_status": "parsed" if extracted is not None else "unparsed",
            "extraction_method": source}
