import base64
import json
import os
from typing import Any, Dict

import tempfile
from requests_toolbelt.multipart import decoder as mp_decoder
from langchain_community.document_loaders import PyPDFLoader

from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")


RESUME_SCHEMA: Dict[str, Any] = {
    "name": "resume_sections",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "PersonalInformation": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "FullName": {"type": "string"},
                    "Email": {"type": "string"},
                    "Phone": {"type": "string"},
                    "Location": {"type": "string"},
                    "Links": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["FullName", "Email", "Phone", "Location", "Links"],
            },
            "Education": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "Institution": {"type": "string"},
                        "Degree": {"type": "string"},
                        "FieldOfStudy": {"type": "string"},
                        "StartDate": {"type": "string"},
                        "EndDate": {"type": "string"},
                        "Notes": {"type": "string"},
                    },
                    "required": [
                        "Institution",
                        "Degree",
                        "FieldOfStudy",
                        "StartDate",
                        "EndDate",
                        "Notes",
                    ],
                },
            },
            "WorkHistory": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "Company": {"type": "string"},
                        "Title": {"type": "string"},
                        "Location": {"type": "string"},
                        "StartDate": {"type": "string"},
                        "EndDate": {"type": "string"},
                        "Highlights": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": [
                        "Company",
                        "Title",
                        "Location",
                        "StartDate",
                        "EndDate",
                        "Highlights",
                    ],
                },
            },
            "Certifications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "Name": {"type": "string"},
                        "Issuer": {"type": "string"},
                        "Date": {"type": "string"},
                        "CredentialId": {"type": "string"},
                        "Url": {"type": "string"},
                    },
                    "required": ["Name", "Issuer", "Date", "CredentialId", "Url"],
                },
            },
        },
        "required": [
            "PersonalInformation",
            "Education",
            "WorkHistory",
            "Certifications",
        ],
    },
}


def _json_response(status_code: int, body: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {"content-type": "application/json"},
        "body": json.dumps(body),
    }

# Parse the event body as JSON

def _get_body(event: Dict[str, Any]) -> Dict[str, Any]:
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8")
    return json.loads(body) if body else {}

def _get_raw_body_bytes(event: Dict[str, Any]) -> bytes:
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        return base64.b64decode(body)
    return body.encode("utf-8")


def _get_content_type(event: Dict[str, Any]) -> str:
    headers = event.get("headers") or {}
    # API Gateway can vary casing
    return headers.get("content-type") or headers.get("Content-Type") or ""


def _extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    # Write to /tmp because PyPDFLoader expects a file path
    with tempfile.NamedTemporaryFile(suffix=".pdf", dir="/tmp", delete=False) as f:
        f.write(pdf_bytes)
        pdf_path = f.name

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    # Join page contents
    return "\n\n".join(d.page_content for d in docs).strip()


def _parse_multipart_for_pdf(event: Dict[str, Any]) -> str:
    content_type = _get_content_type(event)
    raw = _get_raw_body_bytes(event)

    multipart = mp_decoder.MultipartDecoder(raw, content_type)

    pdf_bytes = None
    filename = None

    for part in multipart.parts:
        cd = part.headers.get(b"Content-Disposition", b"").decode("utf-8", errors="ignore")
        ct = part.headers.get(b"Content-Type", b"").decode("utf-8", errors="ignore")

        # Expect: form field name="file"
        if 'name="file"' in cd:
            pdf_bytes = part.content
            # Extract filename if present
            if "filename=" in cd:
                filename = cd.split("filename=")[-1].strip().strip('"')
            # Basic content-type check (some clients omit it)
            if ct and "pdf" not in ct.lower() and not (filename or "").lower().endswith(".pdf"):
                raise ValueError("Uploaded file is not a PDF")

    if not pdf_bytes:
        raise ValueError('Missing multipart field "file"')

    return _extract_text_from_pdf_bytes(pdf_bytes)


def lambda_handler(event: Dict[str, Any], context) -> Dict[str, Any]:
    try:
        content_type = _get_content_type(event).lower()

        if content_type.startswith("multipart/form-data"):
            resume_text = _parse_multipart_for_pdf(event)
        else:
            payload = _get_body(event)  # your existing JSON parser
            resume_text = (payload.get("resume_text") or "").strip()

    except ValueError as e:
        return _json_response(400, {"error": str(e)})
    except Exception:
        return _json_response(400, {"error": "Invalid request body"})

    if not resume_text:
        return _json_response(400, {"error": "No resume text extracted"})

    # (optional) size guardrail
    if len(resume_text) > 200_000:
        resume_text = resume_text[:200_000]

    instructions = (
        "You extract structured information from resumes.\n"
        "Rules:\n"
        "- Only use information present in the resume text.\n"
        "- If a field is missing, return an empty string, empty array, or reasonable empty object values.\n"
        "- Do not invent employers, degrees, dates, or certifications.\n"
        "- Return data that matches the provided JSON Schema exactly.\n"
    )

    # Responses API + Structured Outputs uses text.format for json_schema. :contentReference[oaicite:3]{index=3}
    resp = client.responses.create(
        model=MODEL,
        instructions=instructions,
        input=f"Extract the resume sections from this text:\n\n{resume_text}",
        text={
            "format": {
                "type": "json_schema",
                "name": RESUME_SCHEMA["name"],  # REQUIRED
                "schema": RESUME_SCHEMA["schema"],  # REQUIRED (the JSON Schema object)
                "strict": RESUME_SCHEMA.get("strict", True),
                # "description": "Resume sections extractor"  # optional
            }
        },
    )

    # output_text should contain the JSON string (schema-valid).
    try:
        extracted = json.loads(resp.output_text)
    except Exception:
        return _json_response(
            502, {"error": "Model returned non-JSON output", "raw": resp.output_text}
        )

    return _json_response(200, extracted)
