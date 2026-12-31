"""Camera views and pixel observations of the MuJoCo workcell."""

import mujoco as mj
import numpy as np

THIRD_CAMERA = "Third-Cam"
WRIST_CAMERA = "wrist_cam"
VIEWS = ("overview", THIRD_CAMERA, WRIST_CAMERA, "basket_view", "workcell")
CAMERA_HEIGHT, CAMERA_WIDTH = 480, 640


def select_view(cam, model, name):
    """Select one of the workcell cameras or reset the free view."""
    if name == "free":
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0, 0.14, 0.14]
        cam.distance = 0.72
        cam.azimuth, cam.elevation = 48, -40
    else:
        cam.type = mj.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = model.camera(name).id


def render_views(model, data):
    """Yield a high-resolution RGB image from each named view."""
    with mj.Renderer(model, height=1200, width=1600) as renderer:
        for view in VIEWS:
            renderer.update_scene(data, camera=view)
            yield view, renderer.render()


def observation_renderer(model):
    return mj.Renderer(model, height=CAMERA_HEIGHT, width=CAMERA_WIDTH)


def capture_observation(renderer, model, data):
    """Render both RGB cameras and the overhead per-pixel body IDs."""
    renderer.update_scene(data, camera=THIRD_CAMERA)
    third = renderer.render()
    bodies = visible_bodies(renderer, model)
    renderer.update_scene(data, camera=WRIST_CAMERA)
    return third, renderer.render(), bodies


def visible_bodies(renderer, model):
    """Per-pixel body IDs for the scene currently loaded into the renderer."""
    renderer.enable_segmentation_rendering()
    try:
        seg = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    ids, kinds = seg[:, :, 0], seg[:, :, 1]
    valid = (kinds == mj.mjtObj.mjOBJ_GEOM) & (ids >= 0)
    return np.where(valid, model.geom_bodyid[np.where(valid, ids, 0)], -1)


def draw_target_marker(window, data, target):
    """Draw brackets only in the live Third-Cam, even for a fully buried toy."""
    with window.lock():
        scene = window.user_scn
        scene.ngeom = 0
        if target is None:
            return
        cam = data.cam(THIRD_CAMERA)
        # Bring the marker forward along the camera ray to avoid occlusion.
        center = cam.xpos + 0.4 * (data.body(target).xipos - cam.xpos)
        right, up = cam.xmat.reshape(3, 3).T[:2] * 0.016
        line = mj.mjtGeom.mjGEOM_LINE
        for x in (right, -right):
            for y in (up, -up):
                corner = center + x + y
                for direction in (x, y):
                    geom = scene.geoms[scene.ngeom]
                    mj.mjv_initGeom(
                        geom,
                        line,
                        np.zeros(3),
                        corner,
                        np.eye(3).ravel(),
                        np.array([0.1, 1, 0.55, 1], dtype=np.float32),
                    )
                    mj.mjv_connector(geom, line, 4, corner, corner - 0.55 * direction)
                    geom.emission = 1
                    scene.ngeom += 1
