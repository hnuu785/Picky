"""At most one in-bin relocation and one delivery, with a fresh observation between them."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import ImageDraw

import agent
import openai_agent
from baselines import choose_baseline
from camera import Observation, observe, unproject
from evaluation import delivered_objects, object_kind
from grasp import pick_from_pile, plan_grasp
from metrics import score_target
from placement import find_free_space
from playback import Playback
from relocation_check import check_relocation

PROVIDERS = {"hydrogen": ("Hydrogen", agent), "openai": ("OpenAI", openai_agent)}


def mark_destination(demo: Playback, image: Observation, point: tuple, xy: np.ndarray):
    """Overlay a cyan grasp, a green landing circle and a white path on the viewer inset."""
    marked = image.marked(point)
    cam = demo.model.camera(image.camera_name)
    origin = demo.data.cam_xpos[cam.id]
    floor = demo.model.geom("source_floor")
    depth = origin[2] - demo.data.geom_xpos[floor.id, 2] - floor.size[2]
    scale = marked.height / (2 * depth * np.tan(np.deg2rad(cam.fovy[0]) / 2))
    x, y = (xy - origin[:2]) * scale
    x, y = int(marked.width / 2 + x), int(marked.height / 2 - y)
    u, v = image.pixel(point)
    draw = ImageDraw.Draw(marked)
    draw.line((u, v, x, y), fill="#163545", width=5)
    draw.line((u, v, x, y), fill="white", width=2)
    draw.ellipse((x - 20, y - 20, x + 20, y + 20), outline="#107847", width=4)
    return marked


def run_rearrangement(demo: Playback, output: Path, log: dict, instruction: str,
                      expected: str | None, show: bool, policy: str = "hydrogen") -> str:
    """Only the request, RGB frame and controller feedback go to the selected model."""
    model, data = demo.model, demo.data
    demo.dual_view = True
    label, provider = PROVIDERS.get(policy, (f"Simulation / {policy}", None))
    log.update(model=provider.MODEL if provider else None, policy=policy,
               expected=expected, steps=[], relocations=0)
    original_target = None
    feedback = ""
    for step in (1, 2):
        if demo.viewer is not None:
            demo.display("Re-observing after relocation")
        image = observe(model, data, "pile")
        image.rgb.save(output / f"{step:02d}_camera.png")
        entry = {"step": step}
        log["steps"].append(entry)
        print(f"Observation {step}   {label}   {instruction}", flush=True)
        if provider:
            decision = provider.choose_action(instruction, image.rgb, feedback)
        else:
            decision = choose_baseline(model, data, image, expected, policy, original_target)
        entry["decision"] = asdict(decision)
        print(decision, flush=True)
        if decision.action == "stop":
            return "stopped"

        moving = decision.action == "move_obstacle"
        if moving and step == 2:
            return "relocation_limit"
        target = image.object_at(model, decision.target_yx)
        entry["target"] = target
        if not target or object_kind(target) != decision.target_kind:
            return "invalid_target_point"
        if expected and expected != decision.target_kind:
            return "wrong_selection"
        if original_target and target != original_target:
            return "different_target"
        original_target = target
        # Simulator-only diagnostics. The chosen action is already fixed.
        entry["metrics"] = score_target(model, data, image, target)
        point = decision.obstacle_yx if moving else decision.target_yx
        selected = image.object_at(model, point)
        entry["selected"] = selected
        if moving and (not selected or selected == target or object_kind(selected) != decision.obstacle_kind):
            return "invalid_blocker_point"

        plan = plan_grasp(model, data, image, point, object_kind(selected), relocating=moving)
        entry["grasp"] = asdict(plan)
        destination = None
        marked = image.marked(point)
        if moving:
            target_xy = unproject(model, data, image, decision.target_yx)[:2]
            obstacle_xy = np.array(plan.surface_xyz_m[:2])
            destination = find_free_space(model, data, image, obstacle_xy, target_xy)
            entry["destination_xy_m"] = destination.tolist()
            start_xy = data.body(selected).xipos[:2].copy()
            marked = mark_destination(demo, image, point, destination)
        marked.save(output / f"{step:02d}_selected.png")
        verb = "Move aside" if moving else "Deliver"
        demo.title = f"Picky  /  {label}  /  {step}. {verb}  /  {object_kind(selected)}"
        if show:
            if demo.viewer is None:
                demo.open(marked)
            else:
                demo.show_selection(marked)

        held = pick_from_pile(model, data, plan, selected, demo.step, place_xy=destination)
        delivered = delivered_objects(model, data)
        entry.update(lifted=held, delivered=delivered)
        log.update(lifted=held, delivered=delivered)
        if held != [selected]:
            return "wrong_pick" if held else "missed_grasp"
        if not moving:
            if delivered != [target]:
                return "wrong_delivery" if delivered else "delivery_failed"
            return "success" if expected else "delivered_unverified"

        result = check_relocation(model, data, selected, start_xy, target, destination)
        entry["relocation"] = result
        print("Relocation:", result, flush=True)
        if not result["success"] or delivered:
            return "relocation_failed"
        log["relocations"] = 1
        feedback = "One obstacle was moved inside the bin. Re-localize the same target. Only pick or stop now."

    return "relocation_limit"
