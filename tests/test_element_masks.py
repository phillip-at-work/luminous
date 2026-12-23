"""
pytest tests/test_element_masks.py -v

Interface tests for the start/end mask hooks of the state tabulation
(`Start Mask Check` / `End Mask Check`, src/state_machine/state-tabulation.md).

Masks are trace-time methods, overridable per class:

- `Camera.start_mask` admits exactly its pixel grid and each pixel's computed
  trajectory - the bundle is matched against the camera's own placement and
  direction routines. `Camera.end_mask` is a forward-trace concern and raises.
- `PointSource.end_mask` is permissive: a point radiates in every direction,
  so the tracer's point-visibility check is itself the acceptance test.
  `PointSource.start_mask` is a forward-trace concern and raises.
"""

import numpy as np

from src.math.vector import Vector
from src.element.detector import Camera
from src.element.source import PointSource


def _bundle(n=5):
    return Vector(np.zeros(n), np.zeros(n), np.zeros(n))


def _camera():
    return Camera(
        node_id="CAM_1",
        width=4,
        height=4,
        position=Vector(0, 0, 0),
        pointing_direction=Vector(0, 0, 1),
        screen_width=1.0,
        screen_height=1.0,
    )


def _point_source():
    return PointSource(node_id="LAMP_1", center=Vector(0, 0, 0), radius=0.1, color=Vector(1, 1, 1))


class TestCameraStartMask:

    def test_admits_the_camera_own_grid_and_trajectories(self):
        camera = _camera()
        pixels = camera.create_screen_coord()
        trajectories = camera._compute_initial_ray_directions(pixels)
        mask = camera.start_mask(pixels, trajectories)
        assert mask.dtype == np.bool_
        assert mask.shape == pixels.x.shape
        assert mask.all()

    def test_rejects_rays_off_the_computed_trajectories(self):
        camera = _camera()
        pixels = camera.create_screen_coord()
        trajectories = camera._compute_initial_ray_directions(pixels)
        off_axis = Vector(trajectories.x + 0.5, trajectories.y, trajectories.z)
        assert not camera.start_mask(pixels, off_axis).any()

    def test_rejects_origins_off_the_pixel_grid(self):
        camera = _camera()
        pixels = camera.create_screen_coord()
        trajectories = camera._compute_initial_ray_directions(pixels)
        displaced = Vector(pixels.x + 0.5, pixels.y, pixels.z)
        assert not camera.start_mask(displaced, trajectories).any()


class TestPointSourceMasks:

    def test_end_mask_admits_every_ray(self):
        bundle = _bundle()
        mask = _point_source().end_mask(bundle, bundle)
        assert mask.dtype == np.bool_
        assert mask.shape == bundle.x.shape
        assert mask.all()
