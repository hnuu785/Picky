"""Choose the next action from an overhead image. No simulator state is used."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, TypeVar

import httpx2
from dotenv import dotenv_values
from google import genai
from google.genai import errors, types
from PIL import Image
from pydantic import Field, TypeAdapter, ValidationError, with_config

MODEL = "gemini-4-hydrogen"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
PROMPT = """You select one doll in a simulated claw machine from an overhead image.
Interpret the user's request, including relative positions, exclusions and colors.
Only dolls in the gray source tray are candidates. The green tray is the exit.
For a unique visible match, return pick, its color and the exact center of its
large rectangular torso. Ignore the head, limbs, shadows and the yellow robot.
Use point_yx = [y, x] normalized to the whole image, top to bottom and left to
right respectively, from 0 through 999. Do not return raw pixel coordinates.
If absent, ambiguous, unsafe to identify, or unrelated to picking one doll,
return stop with both color and point_yx null. Give a brief reason in Korean.
Respond with JSON matching the provided schema."""

CLUTTER_PROMPT = """Select ONE requested toy from this overhead close-up of a bin.
The types are bus (yellow school bus), rhino, android (orange robot figurine),
orca and dragon (two heads). Ignore the yellow robot arm, bin walls and shadows.
If several match a request for one, choose the easiest visible one to grasp.
Prefer an exposed object on top, with room for both jaws away from walls and
neighbors. For equally accessible buses prefer one running left to right.
Return pick, its kind, and a point on the center of the visible roof or main
body. Avoid edges, wheels, limbs and occluded areas. Use point_yx = [y, x]
normalized to the whole image, top to bottom and left to right from 0 to 999.
If a prior attempt failed, reassess this new image and prefer a different
accessible match. Never guess a hidden point. If no clear requested toy is
accessible or the request is unclear, return stop with kind and point_yx null.
Give a brief reason in Korean. Respond with JSON matching the provided schema."""

ACTION_PROMPT = """Choose the next action for a two-finger gripper approaching
from above. Use the current overhead image of the bin and the user's request.
Toys are bus (yellow school bus), rhino, android (orange robot figurine),
orca and dragon (two heads). Ignore the robot arm, tray walls and shadows.

Assess whether the requested toy's thick center is visible AND the fingers
can descend on two opposite sides without another toy blocking either finger.
If the user requests any one of several matches, prefer an accessible match.
Choose exactly one action:
- pick if a match can be grasped directly. Set target_kind and target_yx to
the requested toy and the center of its main body or roof. Both obstacle
fields must be null.
- move_obstacle if no match is directly accessible and one exposed toy covers
the center or blocks finger access. Set target_kind and target_yx to the
requested toy and a point clearly on its VISIBLE part. Set obstacle_kind and
obstacle_yx to that blocking toy and the center of its thick, graspable body.
The controller will place the blocker in free space inside this bin, then
capture a new image. At most one move is allowed. After a move, reassess
from the new image and choose only pick or stop.
- stop if the target is absent, fully hidden, uncertain or no allowed action
can help. Set all kind and coordinate fields to null.

For each point use [y, x], normalized over the ENTIRE image from 0 to 999,
top to bottom then left to right. Never guess occluded points. Avoid wheels,
limbs and edges. Give a brief reason in Korean based on visibility and finger
clearance. Respond with one JSON object with exactly these keys:
action, target_kind, target_yx, obstacle_kind, obstacle_yx, reason.
Use lowercase English kind names and [y, x] arrays, or null as specified."""

Coordinate = Annotated[float, Field(ge=0, le=999)]
Point = tuple[Coordinate, Coordinate]
Kind = Literal["bus", "rhino", "android", "orca", "dragon"]
Result = TypeVar("Result")


def _check_action(action: str, target: str | None, point: Point | None, reason: str) -> None:
    if not reason.strip():
        raise ValueError("A decision needs a reason.")
    if action in ("pick", "move_obstacle") and (target is None or point is None):
        raise ValueError("An active decision needs both a target and a point.")
    if action == "stop" and (target is not None or point is not None):
        raise ValueError("A stop cannot specify a target.")


@with_config(extra="forbid", strict=True)
@dataclass(frozen=True)
class Decision:
    action: Literal["pick", "stop"]
    color: Literal["blue", "red", "yellow"] | None
    point_yx: Point | None
    reason: str

    def __post_init__(self) -> None:
        _check_action(self.action, self.color, self.point_yx, self.reason)


@with_config(extra="forbid", strict=True)
@dataclass(frozen=True)
class ObjectDecision:
    action: Literal["pick", "stop"]
    kind: Kind | None
    point_yx: Point | None
    reason: str

    def __post_init__(self) -> None:
        _check_action(self.action, self.kind, self.point_yx, self.reason)


@with_config(extra="forbid", strict=True)
@dataclass(frozen=True)
class Action:
    action: Literal["pick", "move_obstacle", "stop"]
    target_kind: Kind | None
    target_yx: Point | None
    obstacle_kind: Kind | None
    obstacle_yx: Point | None
    reason: str

    def __post_init__(self) -> None:
        _check_action(self.action, self.target_kind, self.target_yx, self.reason)
        if self.action == "move_obstacle":
            if self.obstacle_kind is None or self.obstacle_yx is None:
                raise ValueError("A move needs a blocking toy and its grasp point.")
            if self.target_yx == self.obstacle_yx:
                raise ValueError("The target and obstacle must be distinct.")
        elif self.obstacle_kind is not None or self.obstacle_yx is not None:
            raise ValueError("Only move_obstacle can identify a blocker.")


# Validate every response locally, including the two-point action format.
DECISION = TypeAdapter(Decision)
OBJECT_DECISION = TypeAdapter(ObjectDecision)
ACTION = TypeAdapter(Action)


def decide(instruction: str, image: Image.Image) -> Decision:
    return _ask(instruction, image, PROMPT, DECISION)


def choose_object(instruction: str, image: Image.Image, feedback: str = "") -> ObjectDecision:
    """Use a fresh bin image and optional failure feedback, without object IDs."""
    context = f"Previous attempt failed: {feedback.strip()}" if feedback.strip() else ""
    return _ask(instruction, image, CLUTTER_PROMPT, OBJECT_DECISION, context)


def choose_action(instruction: str, image: Image.Image, feedback: str = "") -> Action:
    """Select a direct pick, an in-bin move or a stop from the latest observation."""
    context = f"Controller feedback: {feedback.strip()}" if feedback.strip() else ""
    return _ask(instruction, image, ACTION_PROMPT, ACTION, context)


def _ask(
    instruction: str, image: Image.Image, prompt: str, schema: TypeAdapter[Result], feedback: str = ""
) -> Result:
    """Ask Hydrogen once and fail closed on unavailable or invalid responses."""
    if not instruction.strip():
        raise ValueError("Enter a request for a toy.")
    if feedback:
        instruction += f"\n{feedback}"
    key = os.getenv("GEMINI_API_KEY") or dotenv_values(ENV_FILE).get("GEMINI_API_KEY")
    if not key or not key.strip():
        raise RuntimeError("Set GEMINI_API_KEY in the environment or the project .env file.")

    options = types.HttpOptions(
        api_version="v1beta", timeout=60_000,
        retry_options=types.HttpRetryOptions(
            attempts=2,
            initial_delay=15. if schema is ACTION else 2.,
            http_status_codes=[502, 503, 504],
        ),
    )
    config = types.GenerateContentConfig(
        system_instruction=prompt,
        response_mime_type="application/json",
        response_json_schema=schema.json_schema(),
    )
    if schema is ACTION:
        config.thinking_config = types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
    try:
        with genai.Client(api_key=key.strip(), http_options=options) as client:
            response = client.models.generate_content(
                model=MODEL, contents=[image, instruction], config=config
            )
    except errors.APIError as exc:
        raise RuntimeError(f"Hydrogen request failed (HTTP {exc.code}).") from None
    except (httpx2.HTTPError, ValueError) as exc:
        raise RuntimeError(f"Hydrogen request failed ({type(exc).__name__}).") from None

    try:
        return schema.validate_json(response.text or "")
    except ValidationError:
        raise ValueError("Hydrogen returned an invalid decision. No motion requested.") from None
