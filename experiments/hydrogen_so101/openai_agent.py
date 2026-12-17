"""Phase 4 decisions via the OpenAI Responses API. No simulator state is sent."""

import base64
from io import BytesIO
import os

from dotenv import dotenv_values
import httpx2
from PIL import Image

from agent import ACTION, ACTION_PROMPT, ENV_FILE, Action

MODEL = "gpt-6.1-terra"
ENDPOINT = "https://api.openai.com/v1/responses"


def _schema() -> dict:
    """Encode the two equal-type tuple slots as a fixed-length JSON array."""
    schema = ACTION.json_schema()
    for key in ("target_yx", "obstacle_yx"):
        array = schema["properties"][key]["anyOf"][0]
        array["items"] = array.pop("prefixItems")[0]
    return schema


def _read_action(payload: dict) -> Action:
    """Only a completed, unambiguous message can authorize motion."""
    if payload.get("status") != "completed":
        raise RuntimeError("OpenAI did not complete the response. No motion requested.")
    messages = [item for item in payload["output"] if item["type"] == "message"]
    if len(messages) != 1 or messages[0].get("status") != "completed":
        raise ValueError("Expected one completed OpenAI message.")
    content = messages[0]["content"]
    if len(content) != 1 or content[0]["type"] != "output_text":
        raise ValueError("Expected one decision without a refusal.")
    return ACTION.validate_json(content[0]["text"])


def choose_action(instruction: str, image: Image.Image, feedback: str = "") -> Action:
    """Use the same instructions, RGB view and normalized [y, x] points as Hydrogen."""
    if not instruction.strip():
        raise ValueError("Enter a request for a toy.")
    key = os.getenv("OPENAI_API_KEY") or dotenv_values(ENV_FILE).get("OPENAI_API_KEY")
    if not key or not key.strip():
        raise RuntimeError("Set OPENAI_API_KEY in the environment or the project .env file.")
    if feedback.strip():
        instruction += f"\nController feedback: {feedback.strip()}"

    png = BytesIO()
    image.save(png, format="PNG")
    encoded = base64.b64encode(png.getvalue()).decode("ascii")
    request = {
        "model": MODEL,
        "store": False,
        "instructions": ACTION_PROMPT,
        "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": f"data:image/png;base64,{encoded}"},
            {"type": "input_text", "text": instruction},
        ]}],
        "text": {"format": {
            "type": "json_schema", "name": "pick_action", "strict": True, "schema": _schema(),
        }},
        "max_output_tokens": 2048,
    }
    try:
        response = httpx2.post(ENDPOINT, headers={"Authorization": f"Bearer {key.strip()}"},
                               json=request, timeout=60.)
    except (httpx2.HTTPError, ValueError) as exc:
        raise RuntimeError(f"OpenAI request failed ({type(exc).__name__}).") from None
    # Error bodies may include credential fragments. Never include them in the run log.
    if response.status_code != 200:
        raise RuntimeError(f"OpenAI request failed (HTTP {response.status_code}).")
    try:
        return _read_action(response.json())
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError("OpenAI returned an invalid decision. No motion requested.") from None
