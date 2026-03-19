import json
import os
import re
from typing import Dict, Optional

from utils import (
    append_jsonl,
    build_empty_result,
    ensure_required_fields,
    get_schema,
    normalize_structured_data,
    safe_json_loads,
    trim_text,
    utc_timestamp,
)


class LLMExtractionError(Exception):
    """Raised when structured extraction cannot be completed after retries."""


def _build_prompt(text: str, document_type: str) -> str:
    schema = get_schema(document_type)
    schema_json = json.dumps(schema, ensure_ascii=False)

    return f"""
You are an expert information extraction system.

Return ONLY a valid JSON object.
Do NOT include markdown, explanations, or extra text.
Ensure the JSON is strictly parseable using json.loads().
If a field is missing, return an empty string "".
Keep keys exactly as defined in the schema.

The document is likely of type "{document_type}", but verify from content if needed.

Schema:
{schema_json}

Document text:
\"\"\"
{text}
\"\"\"
""".strip()


def extract_structured_data(
    text: str,
    log_path: str = "logs.jsonl",
    document_type: str = "unknown",
    model: Optional[str] = None,
    max_retries: int = 3,
) -> Dict[str, str]:
    """Extract strict JSON using OpenAI and normalize the result."""

    required_fields = list(get_schema(document_type).keys())

    # ✅ Strong empty check
    if not text or len(text.strip()) < 20:
        empty_result = build_empty_result(document_type)
        append_jsonl(
            log_path,
            {
                "timestamp": utc_timestamp(),
                "document_type": document_type,
                "prompt": "N/A",
                "response": "N/A",
                "status": "empty_text",
            },
        )
        return ensure_required_fields(empty_result, required_fields)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model_name = (model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
    prompt = _build_prompt(trim_text(text, 16000), document_type)

    if not api_key:
        fallback = build_empty_result(document_type)
        append_jsonl(
            log_path,
            {
                "timestamp": utc_timestamp(),
                "document_type": document_type,
                "prompt": prompt,
                "response": "Missing OPENAI_API_KEY",
                "status": "llm_skipped",
            },
        )
        return ensure_required_fields(fallback, required_fields)

    try:
        from openai import OpenAI
    except ImportError:
        fallback = build_empty_result(document_type)
        append_jsonl(
            log_path,
            {
                "timestamp": utc_timestamp(),
                "document_type": document_type,
                "prompt": prompt,
                "response": "Missing openai package",
                "status": "llm_skipped",
            },
        )
        return ensure_required_fields(fallback, required_fields)

    client = OpenAI(api_key=api_key)
    last_error = "Unknown LLM error"

    for attempt in range(1, max_retries + 1):
        raw_response = ""

        try:
            completion = client.chat.completions.create(
                model=model_name,
                temperature=0,
                timeout=20,  # ✅ prevents hanging
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise information extraction engine.",
                    },
                    {"role": "user", "content": prompt},
                ],
            )

            raw_response = completion.choices[0].message.content or ""

            # ✅ Robust JSON parsing
            try:
                parsed = safe_json_loads(raw_response)
            except Exception:
                match = re.search(r"\{.*\}", raw_response, re.DOTALL)
                if match:
                    parsed = safe_json_loads(match.group())
                else:
                    raise

            normalized = normalize_structured_data(parsed, document_type)
            normalized = ensure_required_fields(normalized, required_fields)

            append_jsonl(
                log_path,
                {
                    "timestamp": utc_timestamp(),
                    "document_type": document_type,
                    "prompt": prompt,
                    "response": raw_response[:2000],  # ✅ trimmed log
                    "status": "success",
                    "attempt": attempt,
                },
            )

            return normalized

        except Exception as exc:
            last_error = str(exc)

            append_jsonl(
                log_path,
                {
                    "timestamp": utc_timestamp(),
                    "document_type": document_type,
                    "prompt": prompt,
                    "response": raw_response[:2000],
                    "status": "retry",
                    "attempt": attempt,
                    "error": last_error,
                },
            )

    raise LLMExtractionError(last_error)