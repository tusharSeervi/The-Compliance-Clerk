import json
import os
import re
from datetime import datetime, timezone
from typing import Dict, Iterable


ECHALLAN_SCHEMA = {
    "document_type": "echallan",
    "challan_number": "",
    "vehicle_number": "",
    "violation_date": "",
    "amount": "",
    "offence": "",
    "payment_status": "",
}

NA_SCHEMA = {
    "document_type": "na",
    "survey_number": "",
    "land_area": "",
    "owner_name": "",
    "order_date": "",
    "authority": "",
}

FULL_SCHEMA = {
    "document_type": "",
    "challan_number": "",
    "vehicle_number": "",
    "violation_date": "",
    "amount": "",
    "offence": "",
    "payment_status": "",
    "survey_number": "",
    "land_area": "",
    "owner_name": "",
    "order_date": "",
    "authority": "",
}

CSV_COLUMNS = list(FULL_SCHEMA.keys())


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def detect_document_type(text: str) -> str:
    """Classify the document as either echallan or na."""
    lowered = (text or "").lower()

    echallan_keywords = [
        "challan",
        "echallan",
        "e-challan",
        "vehicle",
        "violation",
        "offence",
        "payment",
        "traffic",
    ]
    na_keywords = [
        "survey number",
        "land area",
        "owner",
        "authority",
        "order date",
        "non-agricultural",
        "na order",
        "plot",
    ]

    echallan_score = sum(keyword in lowered for keyword in echallan_keywords)
    na_score = sum(keyword in lowered for keyword in na_keywords)

    if na_score > echallan_score:
        return "na"
    return "echallan"


def get_schema(document_type: str) -> Dict[str, str]:
    if document_type == "na":
        return dict(NA_SCHEMA)
    return dict(ECHALLAN_SCHEMA)


def strip_code_fences(text: str) -> str:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_json_object(text: str) -> str:
    cleaned = strip_code_fences(text)

    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned

    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        return match.group()

    raise ValueError("No valid JSON object found in response.")


def safe_json_loads(text: str) -> Dict:
    return json.loads(extract_json_object(text))


def _coerce_to_string(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def normalize_structured_data(data: Dict, document_type: str) -> Dict[str, str]:
    schema = get_schema(document_type)
    normalized = {}

    for key in schema.keys():
        if key == "document_type":
            normalized[key] = document_type
        else:
            normalized[key] = _coerce_to_string(data.get(key, ""))

    return normalized


def build_empty_result(document_type: str) -> Dict[str, str]:
    return normalize_structured_data({}, document_type)


def append_jsonl(log_path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def save_to_csv(data: Dict[str, str], csv_path: str) -> None:
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is not installed.") from exc

    row = {column: "" for column in CSV_COLUMNS}
    row.update({key: _coerce_to_string(value) for key, value in data.items() if key in row})

    dataframe = pd.DataFrame([row], columns=CSV_COLUMNS)
    file_exists = os.path.exists(csv_path)
    write_header = not file_exists or os.path.getsize(csv_path) == 0
    dataframe.to_csv(csv_path, mode="a", index=False, header=write_header)


def trim_text(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    return text[:max_chars]


def ensure_required_fields(data: Dict[str, str], required_fields: Iterable[str]) -> Dict[str, str]:
    for key in required_fields:
        data.setdefault(key, "")
    return data
