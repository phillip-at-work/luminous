"""
pytest tests/test_reverse_trace_mixed.py -v

Geometric tests for reverse ray traces that REFLECT and REFRACT in sequence:
mirror then glass, glass then mirror, mirror-glass-mirror, and a scene where a
glass sits in the scene but off the ray. Each test uses a 1x1 camera, so one ray
is traced and the log of where it went is the contract (see
`tests/trace_support.py` for the scheme, and
`tests/test_reverse_trace_refraction.py` for the transmission vocabulary).

Two counters carry the story, and they advance independently:
  b:  bounce depth - advanced by a reflection (`R_EXT` off a surface, `R_INT`
      off the inside wall of a volume) and by nothing else
  d:  transmission depth - advanced by a hop across a wall (`T_IN` into a
      volume, `T_OUT` out of one) and by nothing else
So a path that reflects and then crosses a glass reads b=1 while d climbs
0 -> 1 -> 2, and a path that crosses a glass and then reflects reads d=2 while b
climbs 0 -> 1. The `path:` breadcrumb on a `LEG` lists the traversals in order,
and matching that sequence against the geometry is what these tests assert.

Two facts the tracer enforces, and these tests pin:

- A hit on a TRANSPARENT element forks a transmission leg AND a reflection leg
  off its front surface; a leg inside the volume forks again at the far wall.
- A hit on an OPAQUE element forks a reflection leg only - no `T_IN`, no
  `T_OUT`, no Transmission shader. `test_mixed_failure` is that case.
- A detector model runs ONLY where the trajectory reaches a source, so every
  `SHADERS` record is a term of the pixel sum and a dead leg records geometry
  alone. A model belongs to a TRANSITION (`src/state_machine/state-tabulation.md`):
  a glass crossed straight is tinted at BOTH walls - its `T_IN` hop and its `T_OUT`
  hop - so it carries two `transmission_model` rows. `src:` on a shader row counts
  the terms that one call shades at once - a source at the vertex, plus the bounce
  carried back from beyond it.

As in the transmission tests, these scenes clamp the reflection budget with
`clamped_scene(tmp_path, monkeypatch, bounce_count=...)`: 1 for the two-element
paths, 2 for the three-element path, so the subsurface chains stay readable.
Every leg the clamp cuts short reports `bounces_exhausted`, so the truncation is
visible in the log rather than silent.

Viewing a trace in 3D: uncomment the `scene.attach_ray_debugger(...)` line below
each scene - it must stay BEFORE the `scene +=` lines - and run ONE test with
`-s`; press `s` in the window to save a screenshot. Needs `vtk`, installed in
the `luminous` conda env. Left commented out, no test imports vtk at all.
"""

import pytest
from src.math.vector import Vector
from src.element.element import SphereElement
from src.element.source import IsotropicSource
from src.element.detector import Camera
from tests.trace_support import (
    assert_log_matches,
    clamped_scene,
    pixel_is_illuminated,
)


class TestReflectionThenRefraction:
    """A reflection whose reflected leg then crosses a transparent element."""

    @pytest.mark.reflection
    @pytest.mark.transmission
    def test_reflect_then_refract_success(self, tmp_path, monkeypatch):
        """Reflect, then refract: CAM_1 -> MIRROR_1 -> GLASS_1 -> LAMP_1.

        The sensor's ray strikes the mirror; the reflected leg (b=1) enters the
        glass, crosses it, and finds the lamp in direct view of the exit vertex
        (d=2). Light comes back the way it came, tinted at each wall it crosses:
        the Transmission shader runs at the wall the ray leaves (b=1, d=1) and
        again at the wall it entered (b=1, d=0), and the mirror vertex, receiving
        that ray bundle from its child leg, shades at (b=0). Three terms, and the
        only three legs that reach the lamp. The clamp is felt at both glass
        walls - each reports `bounces_exhausted` rather than forking a subsurface
        leg. Pixel must arrive lit.
        """
        scene = clamped_scene(tmp_path, monkeypatch, bounce_count=1)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="reflect_then_refract_success")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(1.7, 0, 1.1),
            radius=0.3,
            color=Vector(1, 1, 1)
        )

        mirror1 = SphereElement(
            node_id="MIRROR_1",
            center=Vector(-0.435, 0, 2.0021),
            radius=0.5,
            color=Vector(0.9, 0.9, 0.9),
            user_params={'specular': 0.8, 'n_s': 50}
        )

        glass1 = SphereElement(
            node_id="GLASS_1",
            center=Vector(0.9738, 0, 1.545),
            radius=0.5,
            color=Vector(0.2, 0.4, 1.0),
            transparent=True,
            refractive_index=1.5,
            user_params={'specular': 0.8, 'n_s': 50}
        )

        # 1x1 camera
        camera = Camera(
            node_id="CAM_1",
            width=1,
            height=1,
            position=Vector(0, 0, 4),
            pointing_direction=Vector(0, 0, -1),
            screen_width=0.01,
            screen_height=0.01
        )

        scene += source
        scene += mirror1
        scene += glass1
        scene += camera
        scene.raytrace()

        assert pixel_is_illuminated(camera), \
            "Ray should reach detector via one reflection and one refraction"

        expected_log = """
            ORIGIN       CAM_1             CAM_1             init_trace                      1
            LEG          CAM_1             START             reverse_leg         1    0   0               CAM_1
            INTERSECT    CAM_1             MIRROR_1          R_EXT               1    0   0  1
            LEG          MIRROR_1          SURF-REFLECT      reverse_leg         2    1   0               CAM_1->R_EXT(MIRROR_1)
            INTERSECT    MIRROR_1          GLASS_1           T_IN                2    1   0  1
            LEG          GLASS_1           TRANS-IN          reverse_leg         3    1   1               CAM_1->R_EXT(MIRROR_1)->T_IN(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               3    1   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         4    1   2               CAM_1->R_EXT(MIRROR_1)->T_IN(GLASS_1)->T_OUT(GLASS_1)
            CONTEXT      GLASS_1           LAMP_1            query_visibility    4    1   2  1
            TERMINATION  GLASS_1           INFINITY          ray_escaped         4    1   2  1
            SHADERS      GLASS_1           GLASS_1           transmission_model  4    1   1  1       1
            TERMINATION  GLASS_1           GLASS_1           bounces_exhausted   4    1   1  1
            SHADERS      MIRROR_1          GLASS_1           transmission_model  4    1   0  1       1
            TERMINATION  MIRROR_1          GLASS_1           bounces_exhausted   4    1   0  1
            SHADERS      CAM_1             MIRROR_1          reflection_model    4    0   0  1       1
            """
        assert_log_matches(scene, expected_log)


class TestRefractionThenReflection:
    """A refraction whose exit leg then bounces off an opaque element."""

    @pytest.mark.reflection
    @pytest.mark.transmission
    def test_refract_then_reflect_success(self, tmp_path, monkeypatch):
        """Refract, then reflect: CAM_1 -> GLASS_1 -> MIRROR_1 -> LAMP_1.

        The ray crosses the glass (`T_IN` then `T_OUT`, d=2) and strikes the
        mirror beyond it. The lamp is in direct view of the glass exit vertex
        (b=0, d=2) and of the mirror's own vertex, so the `CONTEXT` at that
        vertex is followed by a `reflection_model` there, and the mirror's
        reflected leg finds the lamp again at (b=1, d=2). Behind them the glass
        tints the light crossing it at BOTH of its walls: the exit-wall row
        (d=1) carries the lamp at its exit vertex AND the mirror bounce that
        comes back through it, which is why that row reads `src: 2`; the
        entrance-wall row (d=0) carries what the pair left behind, `src: 1`. Its
        subsurface leg is traced, reported, and runs no model. Pixel must arrive
        lit.
        """
        scene = clamped_scene(tmp_path, monkeypatch, bounce_count=1)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="refract_then_reflect_success")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(-0.7, 0, 1.0),
            radius=0.3,
            color=Vector(1, 1, 1)
        )

        glass1 = SphereElement(
            node_id="GLASS_1",
            center=Vector(-0.435, 0, 2.0021),
            radius=0.5,
            color=Vector(0.2, 0.4, 1.0),
            transparent=True,
            refractive_index=1.5,
            user_params={'specular': 0.8, 'n_s': 50}
        )

        mirror1 = SphereElement(
            node_id="MIRROR_1",
            center=Vector(-1.5293, 0, 0.7275),
            radius=0.5,
            color=Vector(0.9, 0.9, 0.9),
            user_params={'specular': 0.8, 'n_s': 50}
        )

        # 1x1 camera
        camera = Camera(
            node_id="CAM_1",
            width=1,
            height=1,
            position=Vector(0, 0, 4),
            pointing_direction=Vector(0, 0, -1),
            screen_width=0.01,
            screen_height=0.01
        )

        scene += source
        scene += glass1
        scene += mirror1
        scene += camera
        scene.raytrace()

        assert pixel_is_illuminated(camera), \
            "Ray should reach detector via one refraction and one reflection"

        expected_log = """
            ORIGIN       CAM_1             CAM_1             init_trace                      1
            LEG          CAM_1             START             reverse_leg         1    0   0               CAM_1
            INTERSECT    CAM_1             GLASS_1           T_IN                1    0   0  1
            LEG          GLASS_1           TRANS-IN          reverse_leg         2    0   1               CAM_1->T_IN(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               2    0   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         3    0   2               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)
            CONTEXT      GLASS_1           LAMP_1            query_visibility    3    0   2  1
            INTERSECT    GLASS_1           MIRROR_1          R_EXT               3    0   2  1
            LEG          MIRROR_1          SURF-REFLECT      reverse_leg         4    1   2               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->R_EXT(MIRROR_1)
            CONTEXT      MIRROR_1          LAMP_1            query_visibility    4    1   2  1
            TERMINATION  MIRROR_1          INFINITY          ray_escaped         4    1   2  1
            CONTEXT      MIRROR_1          LAMP_1            query_visibility    4    0   2  1
            SHADERS      GLASS_1           MIRROR_1          reflection_model    4    0   2  1       1
            SHADERS      GLASS_1           GLASS_1           transmission_model  4    0   1  1       2
            INTERSECT    GLASS_1           GLASS_1           R_INT               4    0   1  1
            LEG          GLASS_1           SUBSURF-REFLECT   reverse_leg         5    1   1               CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               5    1   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         6    1   2               CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)->T_OUT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         6    1   2  1
            TERMINATION  GLASS_1           GLASS_1           bounces_exhausted   6    1   1  1
            SHADERS      CAM_1             GLASS_1           transmission_model  6    0   0  1       1
            INTERSECT    CAM_1             GLASS_1           R_EXT               6    0   0  1
            LEG          GLASS_1           SURF-REFLECT      reverse_leg         7    1   0               CAM_1->R_EXT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         7    1   0  1
            """
        assert_log_matches(scene, expected_log)


class TestAlternatingPaths:
    """Traversals that alternate: reflect, refract, reflect."""

    @pytest.mark.reflection
    @pytest.mark.transmission
    def test_reflect_refract_reflect_success(self, tmp_path, monkeypatch):
        """Four traversals: CAM_1 -> MIRROR_1 -> GLASS_1 -> MIRROR_2 -> LAMP_1.

        The two counters run independently and the log shows it: `b:` walks 0, 1,
        2 across the reflections while `d:` walks 0, 1, 2 across the glass pair,
        and the breadcrumb reads R_EXT(MIRROR_1), then T_IN and T_OUT(GLASS_1),
        then R_EXT(MIRROR_2). MIRROR_2 has the lamp in direct view at (b=1, d=2)
        - CONTEXT, then a `reflection_model` there; the glass tints the light
        crossing it at each of its walls, (b=1, d=1) and (b=1, d=0); MIRROR_1
        shades what comes back to it at b=0. Five terms, and every one of them
        reaches the lamp. The budget is clamped to 2 so the subsurface chains
        stop where they can be read. Pixel must arrive lit.
        """
        scene = clamped_scene(tmp_path, monkeypatch, bounce_count=2)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="reflect_refract_reflect_success")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(1.8, 0, 1.0),
            radius=0.3,
            color=Vector(1, 1, 1)
        )

        mirror1 = SphereElement(
            node_id="MIRROR_1",
            center=Vector(-0.435, 0, 2.0021),
            radius=0.5,
            color=Vector(0.9, 0.9, 0.9),
            user_params={'specular': 0.8, 'n_s': 50}
        )

        glass1 = SphereElement(
            node_id="GLASS_1",
            center=Vector(0.9738, 0, 1.545),
            radius=0.5,
            color=Vector(0.2, 0.4, 1.0),
            transparent=True,
            refractive_index=1.5,
            user_params={'specular': 0.8, 'n_s': 50}
        )

        mirror2 = SphereElement(
            node_id="MIRROR_2",
            center=Vector(2.2558, 0, 0.2348),
            radius=0.5,
            color=Vector(0.9, 0.9, 0.9),
            user_params={'specular': 0.8, 'n_s': 50}
        )

        # 1x1 camera
        camera = Camera(
            node_id="CAM_1",
            width=1,
            height=1,
            position=Vector(0, 0, 4),
            pointing_direction=Vector(0, 0, -1),
            screen_width=0.01,
            screen_height=0.01
        )

        scene += source
        scene += mirror1
        scene += glass1
        scene += mirror2
        scene += camera
        scene.raytrace()

        assert pixel_is_illuminated(camera), \
            "Ray should reach detector via reflection, refraction, reflection"

        expected_log = """
            ORIGIN       CAM_1             CAM_1             init_trace                      1
            LEG          CAM_1             START             reverse_leg         1    0   0               CAM_1
            INTERSECT    CAM_1             MIRROR_1          R_EXT               1    0   0  1
            LEG          MIRROR_1          SURF-REFLECT      reverse_leg         2    1   0               CAM_1->R_EXT(MIRROR_1)
            INTERSECT    MIRROR_1          GLASS_1           T_IN                2    1   0  1
            LEG          GLASS_1           TRANS-IN          reverse_leg         3    1   1               CAM_1->R_EXT(MIRROR_1)->T_IN(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               3    1   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         4    1   2               CAM_1->R_EXT(MIRROR_1)->T_IN(GLASS_1)->T_OUT(GLASS_1)
            CONTEXT      GLASS_1           LAMP_1            query_visibility    4    1   2  1
            INTERSECT    GLASS_1           MIRROR_2          R_EXT               4    1   2  1
            LEG          MIRROR_2          SURF-REFLECT      reverse_leg         5    2   2               CAM_1->R_EXT(MIRROR_1)->T_IN(GLASS_1)->T_OUT(GLASS_1)->R_EXT(MIRROR_2)
            CONTEXT      MIRROR_2          LAMP_1            query_visibility    5    2   2  1
            TERMINATION  MIRROR_2          INFINITY          ray_escaped         5    2   2  1
            CONTEXT      MIRROR_2          LAMP_1            query_visibility    5    1   2  1
            SHADERS      GLASS_1           MIRROR_2          reflection_model    5    1   2  1       1
            SHADERS      GLASS_1           GLASS_1           transmission_model  5    1   1  1       2
            INTERSECT    GLASS_1           GLASS_1           R_INT               5    1   1  1
            LEG          GLASS_1           SUBSURF-REFLECT   reverse_leg         6    2   1               CAM_1->R_EXT(MIRROR_1)->T_IN(GLASS_1)->R_INT(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               6    2   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         7    2   2               CAM_1->R_EXT(MIRROR_1)->T_IN(GLASS_1)->R_INT(GLASS_1)->T_OUT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         7    2   2  1
            TERMINATION  GLASS_1           GLASS_1           bounces_exhausted   7    2   1  1
            SHADERS      MIRROR_1          GLASS_1           transmission_model  7    1   0  1       1
            INTERSECT    MIRROR_1          GLASS_1           R_EXT               7    1   0  1
            LEG          GLASS_1           SURF-REFLECT      reverse_leg         8    2   0               CAM_1->R_EXT(MIRROR_1)->R_EXT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         8    2   0  1
            SHADERS      CAM_1             MIRROR_1          reflection_model    8    0   0  1       1
            """
        assert_log_matches(scene, expected_log)


class TestMixedFailure:
    """A transparent element in the scene that the ray never reaches."""

    @pytest.mark.reflection
    @pytest.mark.transmission
    def test_mixed_failure(self, tmp_path, monkeypatch):
        """A glass the ray never reaches: CAM_1 -> MIRROR_1 -> infinity.

        The ray strikes the mirror and the reflected leg sails past the glass, so
        no `T_IN` record can exist: an OPAQUE hit forks reflection legs only, and
        the transmission machinery never runs. The lamp sits in the mirror's
        shadow, in direct view of no vertex in the tree, so no `CONTEXT` and no
        `SHADERS` record appears either. Five records, no shader, dark pixel.
        """
        scene = clamped_scene(tmp_path, monkeypatch, bounce_count=1)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="mixed_failure")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(0.0, 0, 1.2),
            radius=0.3,
            color=Vector(1, 1, 1)
        )

        mirror1 = SphereElement(
            node_id="MIRROR_1",
            center=Vector(-0.435, 0, 2.0021),
            radius=0.5,
            color=Vector(0.9, 0.9, 0.9),
            user_params={'specular': 0.8, 'n_s': 50}
        )

        glass1 = SphereElement(
            node_id="GLASS_1",
            center=Vector(0.9738, 0, 3.5),
            radius=0.5,
            color=Vector(0.2, 0.4, 1.0),
            transparent=True,
            refractive_index=1.5,
            user_params={'specular': 0.8, 'n_s': 50}
        )

        # 1x1 camera
        camera = Camera(
            node_id="CAM_1",
            width=1,
            height=1,
            position=Vector(0, 0, 4),
            pointing_direction=Vector(0, 0, -1),
            screen_width=0.01,
            screen_height=0.01
        )

        scene += source
        scene += mirror1
        scene += glass1
        scene += camera
        scene.raytrace()

        assert not pixel_is_illuminated(camera), \
            "Ray should NOT reach detector when the reflection finds no source and no glass is crossed"

        expected_log = """
            ORIGIN       CAM_1             CAM_1             init_trace                      1
            LEG          CAM_1             START             reverse_leg         1    0   0               CAM_1
            INTERSECT    CAM_1             MIRROR_1          R_EXT               1    0   0  1
            LEG          MIRROR_1          SURF-REFLECT      reverse_leg         2    1   0               CAM_1->R_EXT(MIRROR_1)
            TERMINATION  MIRROR_1          INFINITY          ray_escaped         2    1   0  1
            """
        assert_log_matches(scene, expected_log)
