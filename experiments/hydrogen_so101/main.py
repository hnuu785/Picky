"""Run the self-contained SO-101 experiment. No hardware or web server is used."""

import argparse
import json
import secrets
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

import agent
from baselines import RULES
from camera import observe, unproject
from clutter import KINDS, run_clutter
from evaluation import delivered_objects, explicit_color, explicit_kind, held_objects
from layouts import load_comparison
from playback import Playback
from rearrange import PROVIDERS, run_rearrangement
from robot import MotionError, pick_and_deliver
from simulation import COLORS, ROOT, load_clutter, load_scene


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Open the static scene without an API call")
    parser.add_argument("--mode", choices=("motion", "hydrogen"))
    parser.add_argument("--scene", choices=("dolls", "clutter", "rearrange"), default="dolls")
    parser.add_argument("--layout", choices=("random", "blocked", "clear"),
                        help="Phase 4 pile layout (default random)")
    parser.add_argument("--policy", choices=(*PROVIDERS, *RULES),
                        help="Phase 4 decision source (default hydrogen). Baselines use simulator masks, no API.")
    parser.add_argument("--objects", type=int, choices=(3, 5, 10, 20), help="Pile size (default 20)")
    parser.add_argument("--seed", type=int, help="Reproduce a random drop")
    parser.add_argument("--max-attempts", type=int, choices=(1, 2, 3), help="Pile attempts (default 2)")
    parser.add_argument("--viewer", action="store_true", help="Show the movement in MuJoCo")
    parser.add_argument("--target", choices=COLORS, help="Fixed target for motion mode (default blue)")
    parser.add_argument("--expect", choices=COLORS + KINDS, help="Label for a free-form request")
    parser.add_argument("--no-video", action="store_true", help="Skip MP4 export")
    parser.add_argument("instruction", nargs="?", help="Natural language request")
    args = parser.parse_args(argv)
    pile = args.scene in ("clutter", "rearrange")
    if (args.layout or args.policy) and args.scene != "rearrange":
        parser.error("--layout and --policy only apply to --scene rearrange.")
    if args.policy == "openai":
        if args.mode is not None:
            parser.error("Use --policy openai without --mode.")
        args.mode = "openai"
    elif args.policy in RULES:
        if args.mode is not None:
            parser.error("Use --policy alone for a simulation baseline.")
        args.mode = "baseline"
        if not args.preview and not (args.expect or explicit_kind(args.instruction or "")):
            parser.error("Specify a target in the request or with --expect.")
    if args.layout in ("blocked", "clear") and (args.seed is not None or args.objects is not None):
        parser.error("The matched scenes have a fixed layout with 20 toys.")
    if args.scene == "rearrange" and args.max_attempts is not None:
        parser.error("Phase 4 allows one relocation and one target pick.")
    if args.mode is None:
        args.mode = "hydrogen" if pile else "motion"
    if pile and args.mode == "motion":
        parser.error("Use --preview or --mode hydrogen for a pile of scanned toys.")
    if not pile and any(x is not None for x in (args.seed, args.objects, args.max_attempts)):
        parser.error("Pile options require --scene clutter or --scene rearrange.")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative.")
    if args.expect and args.expect not in (KINDS if pile else COLORS):
        parser.error("--expect must match the scene's objects.")
    if args.mode == "motion" and (args.instruction or args.expect):
        parser.error("Use --mode hydrogen for natural language and --expect.")
    if args.mode != "motion" and args.target:
        parser.error("--target only applies to fixed-coordinate motion.")
    if not args.preview and args.mode in PROVIDERS and not (args.instruction or "").strip():
        parser.error("Enter a natural language instruction for the model.")
    label = explicit_kind if pile else explicit_color
    if args.expect and label(args.instruction or "") not in (None, args.expect):
        parser.error("--expect conflicts with the request.")
    return args


def run_trial(args: argparse.Namespace, demo: Playback, output: Path, log: dict) -> str:
    """Observe, choose a point, move once, and compare the physical outcome to the request."""
    model, data = demo.model, demo.data
    observation = observe(model, data)
    observation.rgb.save(output / "camera.png")
    if args.preview:
        demo.open()
        return "preview"

    selected = None
    if args.mode == "hydrogen":
        expected = args.expect or explicit_color(args.instruction)
        log.update(model=agent.MODEL, expected=expected)
        print(f"{agent.MODEL}  {args.instruction}", flush=True)
        decision = agent.decide(args.instruction, observation.rgb)
        log["decision"] = asdict(decision)
        print(decision, flush=True)
        if decision.action == "stop":
            return "stopped"

        target = decision.color
        selected = observation.marked(decision.point_yx)
        selected.save(output / "selected.png")
        if expected and target != expected:
            return "wrong_selection"
        surface = unproject(model, data, observation, decision.point_yx)
        log["surface_xyz_m"] = surface.tolist()
        xy = surface[:2]
        demo.title += "  /  Gemini 4 Hydrogen"
    else:
        # Only this control experiment has access to the object's true position.
        target = expected = args.target or "blue"
        log["expected"] = expected
        xy = data.body(target).xpos[:2].copy()
        demo.title += "  /  Fixed coordinates"

    log["pick_xy_m"] = xy.tolist()
    print(f"Target {target} at {np.round(xy, 5)} m", flush=True)
    demo.title += "  /  " + target
    if args.viewer:
        demo.open(selected)
    log["lifted"] = pick_and_deliver(model, data, xy, target, demo.step)
    log["delivered"] = delivered_objects(model, data)
    if log["delivered"] != [target]:
        return "delivery_failed"
    return "success" if expected else "delivered_unverified"


def save_results(output: Path, demo: Playback, log: dict, video: bool) -> None:
    """Persist the physics result first, even if the video encoder is unavailable."""
    result = output / "result.json"
    log["simulation_seconds"] = round(demo.data.time, 3)
    result.write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False), flush=True)
    if not demo.frames:
        return
    observe(demo.model, demo.data).rgb.save(output / "final.png")
    if video:
        try:
            demo.save_video(output / "simulation.mp4")
        except (OSError, RuntimeError) as exc:
            log["video_error"] = str(exc)
            result.write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Video export failed: {exc}", flush=True)


def run(args: argparse.Namespace, output: Path) -> int:
    scene = getattr(args, "scene", "dolls")
    log = {"scene": scene, "mode": "preview" if args.preview else args.mode, "request": args.instruction}
    print(f"Run directory: {output}", flush=True)
    if scene == "rearrange" and args.layout in ("blocked", "clear"):
        log.update(layout=args.layout, objects=20)
        model, data = load_comparison(blocked=args.layout == "blocked")
    elif scene in ("clutter", "rearrange"):
        seed = args.seed if args.seed is not None else secrets.randbits(32)
        count = args.objects or 20
        print(f"Random drop: {count} toys, seed {seed}", flush=True)
        log.update(seed=seed, objects=count, layout="random")
        model, data = load_clutter(seed, count)
    else:
        model, data = load_scene()
    demo = Playback(model, data, "Picky  /  SO-101")
    try:
        try:
            if scene == "rearrange" and not args.preview:
                log["status"] = run_rearrangement(
                    demo, output, log, args.instruction, args.expect or explicit_kind(args.instruction),
                    args.viewer, args.policy or "hydrogen",
                )
            elif scene == "clutter" and not args.preview:
                log["status"] = run_clutter(
                    demo, output, log, args.instruction, args.expect or explicit_kind(args.instruction),
                    args.max_attempts or 2, args.viewer,
                )
            else:
                log["status"] = run_trial(args, demo, output, log)
        except MotionError as exc:
            log.update(status="motion_failed", error=str(exc), held_at_stop=held_objects(model, data),
                       delivered=delivered_objects(model, data))
        except (ValueError, RuntimeError) as exc:
            log.update(status="error", error=str(exc))
        except InterruptedError:
            log["status"] = "viewer_closed"

        save_results(output, demo, log, video=not args.no_video)
        if log["status"] != "viewer_closed":
            demo.wait(log["status"])
    except InterruptedError:
        pass  # The user closed the window during playback.
    finally:
        demo.close()
    return 0 if log["status"] in ("success", "preview") else 1


if __name__ == "__main__":
    options = parse_args()
    directory = ROOT / "outputs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True)
    raise SystemExit(run(options, directory))
