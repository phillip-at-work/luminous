"""
pytest tests/test_reverse_trace_forks.py -v

The state tabulation (`src/state_machine/state-tabulation.md`) decides which
FORKS a surface offers, and a fork that is not offered leaves no leg in the log
and runs no model. Two of its rows are outside every other module's geometry -
all of those elements sit in air at n=1.5 - and this module pins them:

- `Transmit (Brewster or Index-matched)`: a wall whose index equals the medium
  around it reflects exactly nothing (`r` is 0), and no row of the table offers
  such a surface `Reflect`. It forks NO reflection leg, and no `reflection_model`
  runs there. A log that shows an `R_EXT` row off such a wall, with a `SHADERS`
  row beside it, claims a term of zero energy: a traversal that did not occur.
- `Reflect (TIR)` at the wall a ray ENTERS. The tabulation offers TIR at any
  translucent wall, not only at the wall a ray leaves, so a volume LESS dense
  than the medium around it - a void in water: element index 1.0 in a Scene of
  1.5 - total-reflects at its entrance. No ray crosses that wall, and the
  transmitted direction, which does not exist past the critical angle, is never
  computed: a nan in the data is the failure mode this test watches.

Both scenes are also about the PAIR of Transmission shader calls. The tint of a
volume is written at EACH wall, so one traversal of one element is two
`transmission_model` rows. The index-matched scene is the cleanest arithmetic
proof of that: with `r = 0` there is no reflection to divide the light by, and
`t = 1` at both walls, so the pixel is the element's colour multiplied by ITSELF
- one factor per wall, exactly as glass does.

The multi-ray scene (9 pixels) also exercises the per-ray bookkeeping a 1x1
scene cannot: the `T_IN` fork takes 1 ray and the `R_EXT` fork 3, so the two
forks of one surface are different subsets, and the light the transmission
shader tints must be re-expressed in the surface's own index space to be summed.

Viewing a trace in 3D (the ray debugger)

Each test carries a commented-out `scene.attach_ray_debugger(...)` line below the
scene, as in `tests/test_reverse_trace_refraction.py`, whose docstring explains how
to view one test at a time and why the call must precede the `scene +=` lines. The
TIR scene is the one worth opening here: two rays bending off the void's front
surface and one passing through it is a picture of the critical angle, and the log
states it only as a count - `T_IN n: 1` beside `R_EXT n: 3`.
"""

import numpy as np
import pytest

from src.math.vector import Vector
from src.element.element import SphereElement
from src.element.source import IsotropicSource
from src.element.detector import Camera
from src.utilities.logconfig import (
    INTERSECT,
    R_EXT,
    SHADERS,
    T_IN,
    column_of,
    read_log_lines,
    type_of,
)
from tests.trace_support import (
    assert_log_matches,
    clamped_scene,
    pixel_is_illuminated,
    traced_scene,
)


class TestIndexMatchedWall:
    """A wall with no index boundary: the tabulation offers it `Transmit` alone."""

    @pytest.mark.transmission
    def test_index_matched_glass_offers_no_reflect_transition(self, tmp_path):
        """The scene of `test_one_refraction_success`, at `n == Scene` index.

        GLASS_1 is index 1.0 in a Scene of 1.0, so `r` is 0 at both of its walls.
        The tabulation's rows for such a surface list `Transmit (Brewster or
        Index-matched)` and no `Reflect`, so the log is the transmission chain and
        NOTHING else: no `R_EXT` off the front surface, no `R_INT` off the inner
        wall, no `bounces_exhausted` where those legs would have died. The only
        two records are the pair of tints, one per wall; and since `t` is 1 at
        both, the pixel is exactly the colour squared - 0.2 -> 0.04, 0.4 -> 0.16,
        1.0 -> 1.0.
        """
        scene = traced_scene(tmp_path)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="index_matched_wall_no_reflect")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(1.115, 0, 0.286),
            radius=0.3,
            color=Vector(1, 1, 1)
        )

        glass1 = SphereElement(
            node_id="GLASS_1",
            center=Vector(0.35, 0, 2),
            radius=0.5,
            color=Vector(0.2, 0.4, 1.0),
            transparent=True,
            refractive_index=1.0,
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
        scene += camera
        scene.raytrace()

        assert pixel_is_illuminated(camera), \
            "An index-matched wall transmits everything: the pixel must arrive lit"

        expected_log = """
            ORIGIN       CAM_1             CAM_1             init_trace                      1
            LEG          CAM_1             START             reverse_leg         1    0   0               CAM_1
            INTERSECT    CAM_1             GLASS_1           T_IN                1    0   0  1
            LEG          GLASS_1           TRANS-IN          reverse_leg         2    0   1               CAM_1->T_IN(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               2    0   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         3    0   2               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)
            CONTEXT      GLASS_1           LAMP_1            query_visibility    3    0   2  1
            TERMINATION  GLASS_1           INFINITY          ray_escaped         3    0   2  1
            SHADERS      GLASS_1           GLASS_1           transmission_model  3    0   1  1       1
            SHADERS      CAM_1             GLASS_1           transmission_model  3    0   0  1       1
            """
        assert_log_matches(scene, expected_log)

        pixel = np.array(camera._reverse_trace_data.components())[:, 0]
        assert np.allclose(pixel, np.array([0.04, 0.16, 1.0])), \
            "one tint per wall at t=1 on both: the pixel must be the colour SQUARED"


class TestEntranceTotalInternalReflection:
    """A void in water: the tabulation's `Reflect (TIR)` at the ENTRANCE wall."""

    @pytest.mark.transmission
    def test_void_in_water_total_reflects_at_its_entrance(self, tmp_path, monkeypatch):
        """Scene index 1.5, VOID_1 index 1.0: the entrance wall total-reflects.

        Nine pixels fan across the void. Six miss it and escape. Of the three
        that strike it, the pixel on the axis arrives at normal incidence and
        crosses (`T_IN`, `n: 1`); the two off-axis rays strike past the critical
        angle, asin(1.0/1.5) = 41.8 degrees, and take NO transmission fork -
        `Reflect (TIR)` is the only transition the table offers them, and all
        three rays do take the reflection fork (`R_EXT`, `n: 3`). The chain that
        crossed is tinted at both of its walls, and the ray that total-reflected
        carries no transmitted direction at all: the data must stay finite,
        because the refracted vector past the critical angle does not exist.
        """
        scene = clamped_scene(tmp_path, monkeypatch, bounce_count=1, index_of_refraction=1.5)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="void_in_water_entrance_tir")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(0, 0, -1.0),
            radius=0.3,
            color=Vector(1, 1, 1)
        )

        void1 = SphereElement(
            node_id="VOID_1",
            center=Vector(0, 0, 2),
            radius=0.8,
            color=Vector(1, 1, 1),
            transparent=True,
            refractive_index=1.0,
            user_params={'specular': 0.8, 'n_s': 50}
        )

        # 9x1 camera: the fan puts three rays on the sphere, one at normal incidence
        camera = Camera(
            node_id="CAM_2",
            width=9,
            height=1,
            position=Vector(0, 0, 4),
            pointing_direction=Vector(0, 0, -1),
            screen_width=2.0,
            screen_height=0.01
        )

        scene += source
        scene += void1
        scene += camera
        scene.raytrace()

        expected_log = """
            ORIGIN       CAM_2             CAM_2             init_trace                      9
            LEG          CAM_2             START             reverse_leg         1    0   0               CAM_2
            TERMINATION  CAM_2             INFINITY          ray_escaped         1    0   0  6
            INTERSECT    CAM_2             VOID_1            T_IN                1    0   0  1
            LEG          VOID_1            TRANS-IN          reverse_leg         2    0   1               CAM_2->T_IN(VOID_1)
            INTERSECT    VOID_1            VOID_1            T_OUT               2    0   1  1
            LEG          VOID_1            TRANS-OUT         reverse_leg         3    0   2               CAM_2->T_IN(VOID_1)->T_OUT(VOID_1)
            CONTEXT      VOID_1            LAMP_1            query_visibility    3    0   2  1
            TERMINATION  VOID_1            INFINITY          ray_escaped         3    0   2  1
            SHADERS      VOID_1            VOID_1            transmission_model  3    0   1  1       1
            INTERSECT    VOID_1            VOID_1            R_INT               3    0   1  1
            LEG          VOID_1            SUBSURF-REFLECT   reverse_leg         4    1   1               CAM_2->T_IN(VOID_1)->R_INT(VOID_1)
            INTERSECT    VOID_1            VOID_1            T_OUT               4    1   1  1
            LEG          VOID_1            TRANS-OUT         reverse_leg         5    1   2               CAM_2->T_IN(VOID_1)->R_INT(VOID_1)->T_OUT(VOID_1)
            TERMINATION  VOID_1            INFINITY          ray_escaped         5    1   2  1
            TERMINATION  VOID_1            VOID_1            bounces_exhausted   5    1   1  1
            SHADERS      CAM_2             VOID_1            transmission_model  5    0   0  3       1
            INTERSECT    CAM_2             VOID_1            R_EXT               5    0   0  3
            LEG          VOID_1            SURF-REFLECT      reverse_leg         6    1   0               CAM_2->R_EXT(VOID_1)
            TERMINATION  VOID_1            INFINITY          ray_escaped         6    1   0  3
            """
        assert_log_matches(scene, expected_log)

        rows = read_log_lines(scene.log_file)

        forks = [(column_of(row, "action"), int(column_of(row, "n")))
                 for row in rows
                 if type_of(row) == INTERSECT and column_of(row, "from") == "CAM_2"]
        assert forks == [(T_IN, 1), (R_EXT, 3)], \
            ("one ray crosses the entrance wall and three reflect off it: the two "
             "past the critical angle must take no `T_IN` fork at all")

        data = np.array(camera._reverse_trace_data.components())
        assert np.all(np.isfinite(data)), \
            "no ray may be traced with a transmitted direction that does not exist"

        tints = [(column_of(row, "from"), int(column_of(row, "d")), int(column_of(row, "n")))
                 for row in rows
                 if type_of(row) == SHADERS and column_of(row, "action") == "transmission_model"]
        assert tints == [("VOID_1", 1, 1), ("CAM_2", 0, 3)], \
            ("the pair of tints for the one ray that crossed: the far wall inside the "
             "void, and the entrance wall, whose row covers the surface's whole hit set")