import json
import os
import sys
import time

from extractor import extract_text
from llm_handler import LLMExtractionError, extract_structured_data
from utils import append_jsonl, build_empty_result, detect_document_type, save_to_csv, utc_timestamp


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_CSV_PATH = os.path.join(BASE_DIR, "output.csv")
LOG_PATH = os.path.join(BASE_DIR, "logs.jsonl")
ENV_PATH = os.path.join(BASE_DIR, ".env")


def load_env_file(env_path: str) -> None:
    """Load KEY=VALUE pairs from a local .env file if present."""
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            if key and key not in os.environ:
                os.environ[key] = value


def run_pipeline(pdf_path: str) -> dict:
    start_time = time.time()
    document_type = "echallan"

    try:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"{pdf_path} not found")

        text = extract_text(pdf_path)
        document_type = detect_document_type(text)

        if not text or len(text.strip()) < 20:
            result = build_empty_result(document_type)
            append_jsonl(
                LOG_PATH,
                {
                    "timestamp": utc_timestamp(),
                    "document_type": document_type,
                    "file_name": os.path.basename(pdf_path),
                    "prompt": "N/A",
                    "response": "N/A",
                    "status": "empty_pdf",
                },
            )
        else:
            result = extract_structured_data(
                text=text,
                log_path=LOG_PATH,
                document_type=document_type,
            )

    except (FileNotFoundError, ValueError) as exc:
        result = build_empty_result(document_type)
        append_jsonl(
            LOG_PATH,
            {
                "timestamp": utc_timestamp(),
                "document_type": document_type,
                "file_name": os.path.basename(pdf_path),
                "prompt": "N/A",
                "response": "N/A",
                "status": "input_error",
                "error": str(exc),
            },
        )
    except LLMExtractionError as exc:
        result = build_empty_result(document_type)
        append_jsonl(
            LOG_PATH,
            {
                "timestamp": utc_timestamp(),
                "document_type": document_type,
                "file_name": os.path.basename(pdf_path),
                "prompt": "N/A",
                "response": "N/A",
                "status": "llm_failure",
                "error": str(exc),
            },
        )
    except Exception as exc:
        result = build_empty_result(document_type)
        append_jsonl(
            LOG_PATH,
            {
                "timestamp": utc_timestamp(),
                "document_type": document_type,
                "file_name": os.path.basename(pdf_path),
                "prompt": "N/A",
                "response": "N/A",
                "status": "unexpected_error",
                "error": str(exc),
            },
        )

    try:
        save_to_csv(result, OUTPUT_CSV_PATH)
    except Exception as exc:
        append_jsonl(
            LOG_PATH,
            {
                "timestamp": utc_timestamp(),
                "document_type": result.get("document_type", document_type),
                "file_name": os.path.basename(pdf_path),
                "prompt": "N/A",
                "response": "N/A",
                "status": "csv_save_failed",
                "error": str(exc),
            },
        )

    append_jsonl(
        LOG_PATH,
        {
            "timestamp": utc_timestamp(),
            "document_type": result.get("document_type", document_type),
            "file_name": os.path.basename(pdf_path),
            "status": "completed",
            "processing_time_sec": round(time.time() - start_time, 2),
        },
    )

    return result


def main() -> int:
    load_env_file(ENV_PATH)

    if len(sys.argv) < 2:
        print(json.dumps({"error": "Usage: python main.py <pdf_path>"}))
        return 1

    pdf_path = sys.argv[1]
    result = run_pipeline(pdf_path)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
