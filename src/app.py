import base64
import json
import os
from typing import Any, Dict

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


def _get_body(event: Dict[str, Any]) -> Dict[str, Any]:
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8")
    return json.loads(body) if body else {}


def lambda_handler(event: Dict[str, Any], context) -> Dict[str, Any]:
    try:
        payload = _get_body(event)
    except Exception:
        return _json_response(400, {"error": "Invalid JSON body"})

    resume_text = (payload.get("resume_text") or "").strip()
    if not resume_text:
        return _json_response(400, {"error": "resume_text is required"})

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
