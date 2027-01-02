"""Stateless observation-to-action requests to GPT-6.3 Astra."""

import base64
import json
from io import BytesIO

import httpx
import numpy as np
from PIL import Image

MODEL = "gpt-6.3-astra"
REASONING_EFFORT = "low"
MIN_ACTIONS, MAX_ACTIONS = 3, 15
ACTION_FIELDS = ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")
TOOL_NAME = "emit_eef_actions"
ACTION_TOOL = {
    "type": "function",
    "name": TOOL_NAME,
    "description": "Emit the next chunk of absolute SO-101 gripper poses, in execution order.",
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "minItems": MIN_ACTIONS,
                "maxItems": MAX_ACTIONS,
                "items": {
                    "type": "object",
                    "properties": {name: {"type": "number"} for name in ACTION_FIELDS},
                    "required": list(ACTION_FIELDS),
                    "additionalProperties": False,
                },
            },
        },
        "required": ["actions"],
        "additionalProperties": False,
    },
}


def image_input(rgb: np.ndarray) -> dict:
    image = Image.fromarray(rgb)
    image.thumbnail((448, 336))
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=88)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}", "detail": "high"}


def decode_actions(response: dict) -> np.ndarray:
    """Validate the entire chunk before any action is applied."""
    if response.get("status") != "completed":
        details = response.get("incomplete_details") or response.get("error") or {}
        reason = details.get("reason") or details.get("code") or response.get("status")
        raise ValueError(f"OpenAI response did not complete ({reason}).")
    calls = [item for item in response.get("output", []) if item.get("type") == "function_call"]
    if len(calls) != 1 or calls[0].get("name") != TOOL_NAME:
        raise ValueError(f"Expected one {TOOL_NAME} function call.")

    try:
        arguments = json.loads(calls[0]["arguments"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Malformed action arguments.") from exc
    chunk = arguments.get("actions") if isinstance(arguments, dict) else None
    if not isinstance(chunk, list) or not MIN_ACTIONS <= len(chunk) <= MAX_ACTIONS:
        raise ValueError(f"Expected {MIN_ACTIONS} to {MAX_ACTIONS} actions.")
    if any(
        not isinstance(action, dict)
        or set(action) != set(ACTION_FIELDS)
        or any(type(value) not in (int, float) or not -1.0 <= value <= 1.0 for value in action.values())
        for action in chunk
    ):
        raise ValueError("Each action must contain eight finite numeric pose and gripper values.")

    actions = np.array([[action[field] for field in ACTION_FIELDS] for action in chunk], dtype=float)
    quat = actions[:, 3:7]
    norm = np.linalg.norm(quat, axis=1)
    if (abs(norm - 1) > 0.05).any() or (actions[:, -1] < 0).any():
        raise ValueError("Expected near-unit wxyz quaternions and gripper closure in [0, 1].")
    quat /= norm[:, None]
    return actions


class DirectPolicy:
    def __init__(self, client: httpx.AsyncClient):
        self.client = client

    async def select_actions(self, instructions: str, content: list[dict]) -> tuple[np.ndarray, dict]:
        response = await self.client.post(
            "/v1/responses",
            json={
                "model": MODEL,
                "reasoning": {"effort": REASONING_EFFORT},
                "instructions": instructions,
                "input": [{"role": "user", "content": content}],
                "tools": [ACTION_TOOL],
                "tool_choice": {"type": "function", "name": TOOL_NAME},
                "parallel_tool_calls": False,
                "max_output_tokens": 8192,
                "store": False,
            },
        )
        if response.is_error:
            try:
                error = response.json().get("error", {})
            except ValueError:
                error = {}
            code = error.get("code") or error.get("type") or "request_failed"
            raise RuntimeError(f"OpenAI Responses API returned HTTP {response.status_code} ({code}).")
        result = response.json()
        return decode_actions(result), result.get("usage") or {}
