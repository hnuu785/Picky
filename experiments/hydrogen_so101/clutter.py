"""Observe a pile, make a single direct grasp, and re-observe after a missed pick."""

from dataclasses import asdict
from pathlib import Path

import agent
from camera import observe
from evaluation import delivered_objects, object_kind
from grasp import pick_from_pile, plan_grasp
from playback import Playback
from robot import MotionError

KINDS = ("bus", "rhino", "android", "dragon", "orca")


def run_clutter(demo: Playback, output: Path, log: dict, instruction: str,
                expected: str | None, max_attempts: int, show: bool) -> str:
    model, data = demo.model, demo.data
    attempts = []
    log.update(model=agent.MODEL, expected=expected, attempts=attempts)
    feedback = ""
    for number in range(1, max_attempts + 1):
        print(f"Attempt {number}/{max_attempts}   {agent.MODEL}   {instruction}", flush=True)
        entry = {"attempt": number}
        attempts.append(entry)
        if demo.viewer is not None:
            demo.display("Observing again")
        image = observe(model, data, "pile")
        image.rgb.save(output / f"{number:02d}_camera.png")
        decision = agent.choose_object(instruction, image.rgb, feedback)
        entry["decision"] = asdict(decision)
        print(decision, flush=True)
        if decision.action == "stop":
            entry["status"] = "stopped"
            return "stopped"

        point = decision.point_yx
        marked = image.marked(point)
        marked.save(output / f"{number:02d}_selected.png")
        # Only the scorer sees MuJoCo identities. No state-derived positions are
        # provided to Hydrogen or used to refine its selected pixel.
        selected = image.object_at(model, point)
        entry["selected"] = selected
        if not selected or object_kind(selected) != decision.kind or (expected and expected != decision.kind):
            entry["status"] = "wrong_selection"
            feedback = f"Point {point} missed the requested toy. Pick another clear center."
            continue

        try:
            plan = plan_grasp(model, data, image, point, decision.kind)
        except ValueError as exc:
            entry.update(status="unreachable", error=str(exc))
            feedback = f"Point {point} was unreachable. Prefer an object away from the walls."
            continue
        entry["grasp"] = asdict(plan)
        print(f"Grasp {plan}", flush=True)
        if show:
            demo.title = f"Picky  /  SO-101  /  Gemini 4 Hydrogen  /  {decision.kind}  /  {number}"
            if demo.viewer is None:
                demo.open(marked)
            else:
                demo.show_selection(marked)
        try:
            held = pick_from_pile(model, data, plan, selected, demo.step)
        except MotionError as exc:
            entry.update(status="motion_failed", error=str(exc))
            raise  # Stop on a collision. Do not continue a trajectory from an unknown pose.

        delivered = delivered_objects(model, data)
        entry.update(lifted=held, delivered=delivered)
        log.update(lifted=held, delivered=delivered)
        if delivered:
            success = held == delivered == [selected]
            entry["status"] = "success" if success else "wrong_delivery"
            if success and expected is None:
                entry["status"] = "delivered_unverified"
            return entry["status"]
        if held == [selected]:
            entry["status"] = "delivery_failed"
            return "delivery_failed"  # Do not risk a second discharge after a dropped load.
        entry["status"] = "wrong_pick" if held else "missed_grasp"
        feedback = f"Grasp failed at {point}. Look for a different exposed match with more space."
    return attempts[-1]["status"]
