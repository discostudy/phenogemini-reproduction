"""Structured phenotype-genotype extraction from PDF via the OpenAI Responses API."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent


def request_spec(pdf_name: str, vector_store_id: str) -> dict:
    prompt = (BASE / "prompts/extraction_prompt.txt").read_text(encoding="utf-8").replace("{file_name}", pdf_name)
    return {
        "model": "gpt-4.1",
        "input": prompt,
        "tools": [{"type": "file_search", "vector_store_ids": [vector_store_id]}],
    }


def decode(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.I)
        t = re.sub(r"\s*```$", "", t)
    return json.loads(t)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        args.output.write_text(
            json.dumps(request_spec(args.pdf.name, "DRY_RUN_VECTOR_STORE"), indent=2) + "\n",
            encoding="utf-8",
        )
        return

    if not args.pdf.is_file():
        raise FileNotFoundError(args.pdf)

    from openai import OpenAI
    import jsonschema

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    store = None
    uploaded = None
    result = {
        "pdf_name": args.pdf.name,
        "pdf_sha256": hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
    }
    try:
        store = client.vector_stores.create(name="PhenoGemini extraction")
        with args.pdf.open("rb") as f:
            uploaded = client.files.create(file=f, purpose="assistants")
        status = client.vector_stores.files.create_and_poll(
            vector_store_id=store.id, file_id=uploaded.id
        )
        if status.status != "completed":
            raise RuntimeError("Vector-store ingestion did not complete: " + status.status)
        response = client.responses.create(**request_spec(args.pdf.name, store.id))
        result["response"] = response.model_dump(mode="json")
        result["raw_response"] = response.output_text
        try:
            payload = decode(response.output_text)
            schema = json.loads((BASE / "schema.json").read_text(encoding="utf-8"))
            jsonschema.validate(payload, schema)
            result.update(status="structured", extraction=payload)
        except (ValueError, jsonschema.ValidationError) as err:
            result.update(status="unstructured_or_schema_error", error=str(err))
    except Exception as err:
        result.update(status="api_or_processing_error", error_type=type(err).__name__)
        raise
    finally:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if store is not None:
            try:
                client.vector_stores.delete(store.id)
            except Exception:
                pass
        if uploaded is not None:
            try:
                client.files.delete(uploaded.id)
            except Exception:
                pass


if __name__ == "__main__":
    main()
