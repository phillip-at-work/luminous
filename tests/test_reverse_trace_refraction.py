"""
pytest tests/test_reverse_trace_refraction.py -v

Geometric tests for reverse ray tracing through TRANSPARENT elements: one, two
and three refractions, each as a success and a failure scene. Every test uses a
1x1 camera, so exactly one ray is traced and the whole scene is decided by where
that ray goes.

The convention these tests use: ONE refraction is one transparent element
traversed - a `T_IN` hop into the volume and its matching `T_OUT` hop out. A
"two refractions" scene therefore puts two transparent elements in one chain,
and its breadcrumb reads
`CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->T_OUT(GLASS_2)`.

Reading these logs, top to bottom:
  T_IN / T_OUT   the two transmission hops across a volume's walls
  R_EXT          reflection off the outside of a surface - the fork EVERY hit takes
  R_INT          reflection off the inside wall of a volume (subsurface)
  CONTEXT        the vertex named by `from:` has the source in direct view
  SHADERS        a detector model ran, and its result is a term of the pixel sum.
                 A model belongs to a TRANSITION, per
                 `src/state_machine/state-tabulation.md`: `transmission_model` tints
                 the light crossing ONE WALL of a volume, `reflection_model` shades
                 the surface a ray bounced off. A volume crossed straight is two
                 `Transmit` transitions - `T_IN` and `T_OUT` - so it is tinted twice,
                 once at each wall, and a chain of n elements carries 2n
                 `transmission_model` rows. A model is called ONLY on a trajectory
                 that reaches a source, so a dead leg has no row here: every
                 `SHADERS` record is light that arrived. `src:` counts the terms that
                 one call shades at once.
  TERMINATION    a leg that ends here (escaped to infinity, budget spent)
  b:             bounce depth - reflections only; transmission never advances it
  d:             transmission depth - one per hop across a wall, so a chain of n
                 elements reads 2n at its far vertex

An element is transparent by `transparent=True` plus a `refractive_index`, and
the Scene's own index (air, 1.0) is the other side of every refraction. A hit on
a transparent element forks three legs - into the volume (`T_IN`) and off the
front surface (`R_EXT`) - and each wall inside the volume forks again, at its far
wall (`T_OUT`) and off that wall (`R_INT`). So these scenes are trees, not lines:
the log descends a fork, unwinds it, and shades each vertex as it climbs back
out. The `path:` breadcrumb on a `LEG` is the route that produced it.

These scenes clamp the reflection budget, with
`clamped_scene(tmp_path, monkeypatch, bounce_count=1)` - see
`tests/trace_support.py` for why. At the production budget of 10 a single
transparent sphere spawns a subsurface chain ten bounces deep (dozens of records
for one element) and a chain of three runs into the hundreds. The clamp shortens
the tree and changes no geometry: the transmission chain under test stays whole,
and every leg it cuts short reports `bounces_exhausted`. It also keeps these
logs readable in a second way. The subsurface leg off a glass's inner wall is
traced in full - `R_INT`, its `T_OUT`, its leg beyond that - and, finding no
source anywhere in it, runs no model, so it costs two `TERMINATION` records and
no `SHADERS` record at all. At the production budget that one dead leg is
roughly two records per glass per bounce; at `bounce_count=1` it is two records
per glass, and what is left in the log is the light.

The rule that shapes all of these logs: a leg that never sees a source gathers
no light. The Transmission shader tints light that crosses a wall - the source at
the far end of the chain, or a bounce gathered beyond it - once at each of the two
walls a traversal crosses, and where a chain is sealed inside a volume and finds
neither, it mints nothing. A completed chain therefore lights the pixel, and a
chain that ends in a dark region leaves it dark; the failure tests below are dark
for that reason, and their logs say so.

Names are the `node_id`s each test issues: CAM_1, LAMP_1, GLASS_1. The pass-fail
criterion is the trace log, verbatim; the pixel check beside it is the coarse
end-to-end version of the same question.

Viewing a trace in 3D (the ray debugger)

Every test carries a commented-out `scene.attach_ray_debugger(...)` call on the
line below the scene. Uncomment it to see that test's geometry and the rays it
traced in a vtk window (gold = elements, green = sensor, blue = a leg in the
surrounding medium - the sensor's first leg and any leg outside a volume, cyan = a
leg crossing a volume, red = a leg reflected inside a volume, magenta = a visibility
query to a source, red arrow = the sensor's pointing direction). Press `s` in the
window to save a screenshot into `path`. The plot fires at interpreter exit, so run
ONE test at a time, and give it `-s` so the window receives the event loop:

    pytest "tests/test_reverse_trace_refraction.py::TestSingleRefraction::test_one_refraction_success" -s

It must stay BEFORE the `scene +=` lines (`Scene.__iadd__` is what hands each
element to the debugger), and it needs `vtk`, installed in the `luminous` conda
env. Left commented out, no test imports vtk at all.

Two things the window shows that the log cannot:

- Bending. A ray entering a `refractive_index=1.5` sphere off-axis strikes a curved
  wall at an angle and bends toward the normal; the further from the sphere's axis,
  the sharper the bend. An index-matched element bends NOTHING - Snell's law is an
  equality when the two indices match - so `TestTransmissionIsATint`'s ray runs
  straight through its glass, measured at 0.000 degrees of deviation. That straight
  line is the geometry those tests ask for, not a fault to chase.
- Where a picture ends. A leg is drawn only when it reaches an intersection, so a
  ray that escapes to infinity has no arrow; a chain's last visible arrow is the one
  that hit something, and the magenta arrows are visibility queries, not legs.
"""

import numpy as np
import pytest
from src.math.vector import Vector
from src.element.element import SphereElement
from src.element.source import IsotropicSource
from src.element.detector import Camera
from tests.trace_support import (
    assert_log_matches,
    clamped_scene,
    pixel_is_illuminated,
    traced_scene,
)


class TestSingleRefraction:
    """One transparent element traversed: `T_IN` in, `T_OUT` out."""

    @pytest.mark.transmission
    def test_one_refraction_success(self, tmp_path, monkeypatch):
        """One refraction, and it works: CAM_1 -> GLASS_1 -> LAMP_1.

        The sensor's ray enters the glass, bends, and leaves it; the lamp is in
        direct view of the exit vertex and of no vertex nearer. The lamp is
        hidden from the sensor by the glass itself, so no `emission_model` fires
        - the light the pixel receives crosses the glass and nothing else. That
        light is tinted TWICE, once at each wall the ray crosses, because the
        tabulation gives the Transmission shader to a `Transmit` transition and
        the traversal is two of them: the row at (b=0, d=1) tints the lamp the
        exit vertex sees, at the wall the ray leaves, and the row at (b=0, d=0)
        tints what that left, at the wall the ray entered on its way to the
        sensor. No `reflection_model` row exists, and none should: the
        front-surface reflection leg escapes, and the subsurface leg is walked
        and reported (`R_INT`, its `T_OUT`, its `ray_escaped`) and finds no lamp
        in it, so it runs no model. Pixel must arrive lit.
        """
        scene = clamped_scene(tmp_path, monkeypatch, bounce_count=1)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="one_refraction_success")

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
        scene += glass1
        scene += camera
        scene.raytrace()

        assert pixel_is_illuminated(camera), \
            "Ray should reach detector via one refraction"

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
            INTERSECT    GLASS_1           GLASS_1           R_INT               3    0   1  1
            LEG          GLASS_1           SUBSURF-REFLECT   reverse_leg         4    1   1               CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               4    1   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         5    1   2               CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)->T_OUT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         5    1   2  1
            TERMINATION  GLASS_1           GLASS_1           bounces_exhausted   5    1   1  1
            SHADERS      CAM_1             GLASS_1           transmission_model  5    0   0  1       1
            INTERSECT    CAM_1             GLASS_1           R_EXT               5    0   0  1
            LEG          GLASS_1           SURF-REFLECT      reverse_leg         6    1   0               CAM_1->R_EXT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         6    1   0  1
            """
        assert_log_matches(scene, expected_log)


    @pytest.mark.transmission
    def test_one_refraction_failure(self, tmp_path, monkeypatch):
        """No refraction at all: the glass stands off the sensor's ray.

        The glass sits on the sensor's flank, so the START leg strikes nothing
        and escapes to infinity. There is no `T_IN` record, no context query
        succeeds - the lamp sits behind the glass as seen from the sensor - and
        no shader runs. Three records, no fork, dark pixel.
        """
        scene = clamped_scene(tmp_path, monkeypatch, bounce_count=1)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="one_refraction_failure")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(2.0, 0, 0.5),
            radius=0.3,
            color=Vector(1, 1, 1)
        )

        glass1 = SphereElement(
            node_id="GLASS_1",
            center=Vector(1.0, 0, 2),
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
        scene += glass1
        scene += camera
        scene.raytrace()

        assert not pixel_is_illuminated(camera), \
            "Ray should NOT reach detector when it never enters a transparent element"

        expected_log = """
            ORIGIN       CAM_1             CAM_1             init_trace                      1
            LEG          CAM_1             START             reverse_leg         1    0   0               CAM_1
            TERMINATION  CAM_1             INFINITY          ray_escaped         1    0   0  1
            """
        assert_log_matches(scene, expected_log)


class TestTwoRefractions:
    """Two transparent elements traversed in one chain."""

    @pytest.mark.transmission
    def test_two_refractions_success(self, tmp_path, monkeypatch):
        """Two refractions: CAM_1 -> GLASS_1 -> GLASS_2 -> LAMP_1.

        The ray crosses the first glass, bends into the second, and crosses that
        one too. The `d:` column is the tally of that walk: 0 at the sensor, 1
        entering GLASS_1, 2 leaving it, 3 entering GLASS_2, 4 leaving it - and
        the lamp is in direct view only from that last vertex. Four
        `transmission_model` rows are the whole of the light, one per wall
        crossed, and they multiply down the chain: GLASS_2 tints the lamp at its
        exit wall (d=3) and tints again at its entrance wall (d=2); GLASS_1 tints
        what came back from it at its exit wall (d=1) and again at the wall the
        ray entered (d=0). The subsurface legs run no model. Pixel must arrive
        lit.
        """
        scene = clamped_scene(tmp_path, monkeypatch, bounce_count=1)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="two_refractions_success")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(1.4543, 0, -1.4258),
            radius=0.3,
            color=Vector(1, 1, 1)
        )

        glass1 = SphereElement(
            node_id="GLASS_1",
            center=Vector(0.35, 0, 2),
            radius=0.5,
            color=Vector(0.2, 0.4, 1.0),
            transparent=True,
            refractive_index=1.5,
            user_params={'specular': 0.8, 'n_s': 50}
        )

        glass2 = SphereElement(
            node_id="GLASS_2",
            center=Vector(0.7377, 0, 0.3864),
            radius=0.5,
            color=Vector(1.0, 0.5, 0.2),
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
        scene += glass1
        scene += glass2
        scene += camera
        scene.raytrace()

        assert pixel_is_illuminated(camera), \
            "Ray should reach detector via two refractions"

        expected_log = """
            ORIGIN       CAM_1             CAM_1             init_trace                      1
            LEG          CAM_1             START             reverse_leg         1    0   0               CAM_1
            INTERSECT    CAM_1             GLASS_1           T_IN                1    0   0  1
            LEG          GLASS_1           TRANS-IN          reverse_leg         2    0   1               CAM_1->T_IN(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               2    0   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         3    0   2               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)
            INTERSECT    GLASS_1           GLASS_2           T_IN                3    0   2  1
            LEG          GLASS_2           TRANS-IN          reverse_leg         4    0   3               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)
            INTERSECT    GLASS_2           GLASS_2           T_OUT               4    0   3  1
            LEG          GLASS_2           TRANS-OUT         reverse_leg         5    0   4               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->T_OUT(GLASS_2)
            CONTEXT      GLASS_2           LAMP_1            query_visibility    5    0   4  1
            TERMINATION  GLASS_2           INFINITY          ray_escaped         5    0   4  1
            SHADERS      GLASS_2           GLASS_2           transmission_model  5    0   3  1       1
            INTERSECT    GLASS_2           GLASS_2           R_INT               5    0   3  1
            LEG          GLASS_2           SUBSURF-REFLECT   reverse_leg         6    1   3               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->R_INT(GLASS_2)
            INTERSECT    GLASS_2           GLASS_2           T_OUT               6    1   3  1
            LEG          GLASS_2           TRANS-OUT         reverse_leg         7    1   4               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->R_INT(GLASS_2)->T_OUT(GLASS_2)
            TERMINATION  GLASS_2           INFINITY          ray_escaped         7    1   4  1
            TERMINATION  GLASS_2           GLASS_2           bounces_exhausted   7    1   3  1
            SHADERS      GLASS_1           GLASS_2           transmission_model  7    0   2  1       1
            INTERSECT    GLASS_1           GLASS_2           R_EXT               7    0   2  1
            LEG          GLASS_2           SURF-REFLECT      reverse_leg         8    1   2               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->R_EXT(GLASS_2)
            TERMINATION  GLASS_2           INFINITY          ray_escaped         8    1   2  1
            SHADERS      GLASS_1           GLASS_1           transmission_model  8    0   1  1       1
            INTERSECT    GLASS_1           GLASS_1           R_INT               8    0   1  1
            LEG          GLASS_1           SUBSURF-REFLECT   reverse_leg         9    1   1               CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               9    1   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         10   1   2               CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)->T_OUT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         10   1   2  1
            TERMINATION  GLASS_1           GLASS_1           bounces_exhausted   10   1   1  1
            SHADERS      CAM_1             GLASS_1           transmission_model  10   0   0  1       1
            INTERSECT    CAM_1             GLASS_1           R_EXT               10   0   0  1
            LEG          GLASS_1           SURF-REFLECT      reverse_leg         11   1   0               CAM_1->R_EXT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         11   1   0  1
            """
        assert_log_matches(scene, expected_log)


    @pytest.mark.transmission
    def test_two_refractions_failure(self, tmp_path, monkeypatch):
        """Two requested, one delivered: the chain breaks after GLASS_1.

        GLASS_2 sits off the leg that leaves GLASS_1, so that leg escapes and
        GLASS_2 appears nowhere in the trace: exactly one `T_IN`/`T_OUT` pair,
        and `d:` stops at 2. Its two `transmission_model` rows - (d=1) at the
        exit wall, (d=0) at the entrance wall - are the only light, and they
        carry the lamp that pair reached. The pixel is still lit - by the one
        glass that was crossed - which is exactly why the log is the contract: a
        lit pixel does not certify how many refractions the light went through.
        """
        scene = clamped_scene(tmp_path, monkeypatch, bounce_count=1)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="two_refractions_failure")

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
            refractive_index=1.5,
            user_params={'specular': 0.8, 'n_s': 50}
        )

        glass2 = SphereElement(
            node_id="GLASS_2",
            center=Vector(1.8, 0, 0.4),
            radius=0.5,
            color=Vector(1.0, 0.5, 0.2),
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
        scene += glass1
        scene += glass2
        scene += camera
        scene.raytrace()

        assert pixel_is_illuminated(camera), \
            "The one glass that was crossed must still light the pixel"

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
            INTERSECT    GLASS_1           GLASS_1           R_INT               3    0   1  1
            LEG          GLASS_1           SUBSURF-REFLECT   reverse_leg         4    1   1               CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               4    1   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         5    1   2               CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)->T_OUT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         5    1   2  1
            TERMINATION  GLASS_1           GLASS_1           bounces_exhausted   5    1   1  1
            SHADERS      CAM_1             GLASS_1           transmission_model  5    0   0  1       1
            INTERSECT    CAM_1             GLASS_1           R_EXT               5    0   0  1
            LEG          GLASS_1           SURF-REFLECT      reverse_leg         6    1   0               CAM_1->R_EXT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         6    1   0  1
            """
        assert_log_matches(scene, expected_log)


class TestThreeRefractions:
    """Three transparent elements traversed in one chain."""

    @pytest.mark.transmission
    def test_three_refractions_success(self, tmp_path, monkeypatch):
        """Three refractions: CAM_1 -> GLASS_1 -> GLASS_2 -> GLASS_3 -> LAMP_1.

        The lamp is in direct view of the third glass's exit vertex and nowhere
        nearer, so the light path is exactly three traversals long. The depth
        column is the proof: 0 at the sensor, then 1, 2, 3, 4, 5, 6 - one per
        wall crossed, three enter/exit pairs, none skipped. Six `SHADERS` rows
        are the whole of the light - two per glass, one per wall - and they
        multiply: GLASS_3 tints the lamp it sees at (d=5) and again at its
        entrance wall (d=4), GLASS_2 at (d=3) and (d=2), GLASS_1 at (d=1) and at
        the wall the ray entered (d=0). Pixel must arrive lit.
        """
        scene = clamped_scene(tmp_path, monkeypatch, bounce_count=1)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="three_refractions_success")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(1.1557, 0, -3.1451),
            radius=0.3,
            color=Vector(1, 1, 1)
        )

        glass1 = SphereElement(
            node_id="GLASS_1",
            center=Vector(0.35, 0, 2),
            radius=0.5,
            color=Vector(0.2, 0.4, 1.0),
            transparent=True,
            refractive_index=1.5,
            user_params={'specular': 0.8, 'n_s': 50}
        )

        glass2 = SphereElement(
            node_id="GLASS_2",
            center=Vector(0.7377, 0, 0.3864),
            radius=0.5,
            color=Vector(1.0, 0.5, 0.2),
            transparent=True,
            refractive_index=1.5,
            user_params={'specular': 0.8, 'n_s': 50}
        )

        glass3 = SphereElement(
            node_id="GLASS_3",
            center=Vector(1.1383, 0, -1.1964),
            radius=0.5,
            color=Vector(0.2, 1.0, 0.4),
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
        scene += glass1
        scene += glass2
        scene += glass3
        scene += camera
        scene.raytrace()

        assert pixel_is_illuminated(camera), \
            "Ray should reach detector via three refractions"

        expected_log = """
            ORIGIN       CAM_1             CAM_1             init_trace                      1
            LEG          CAM_1             START             reverse_leg         1    0   0               CAM_1
            INTERSECT    CAM_1             GLASS_1           T_IN                1    0   0  1
            LEG          GLASS_1           TRANS-IN          reverse_leg         2    0   1               CAM_1->T_IN(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               2    0   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         3    0   2               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)
            INTERSECT    GLASS_1           GLASS_2           T_IN                3    0   2  1
            LEG          GLASS_2           TRANS-IN          reverse_leg         4    0   3               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)
            INTERSECT    GLASS_2           GLASS_2           T_OUT               4    0   3  1
            LEG          GLASS_2           TRANS-OUT         reverse_leg         5    0   4               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->T_OUT(GLASS_2)
            INTERSECT    GLASS_2           GLASS_3           T_IN                5    0   4  1
            LEG          GLASS_3           TRANS-IN          reverse_leg         6    0   5               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->T_OUT(GLASS_2)->T_IN(GLASS_3)
            INTERSECT    GLASS_3           GLASS_3           T_OUT               6    0   5  1
            LEG          GLASS_3           TRANS-OUT         reverse_leg         7    0   6               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->T_OUT(GLASS_2)->T_IN(GLASS_3)->T_OUT(GLASS_3)
            CONTEXT      GLASS_3           LAMP_1            query_visibility    7    0   6  1
            TERMINATION  GLASS_3           INFINITY          ray_escaped         7    0   6  1
            SHADERS      GLASS_3           GLASS_3           transmission_model  7    0   5  1       1
            INTERSECT    GLASS_3           GLASS_3           R_INT               7    0   5  1
            LEG          GLASS_3           SUBSURF-REFLECT   reverse_leg         8    1   5               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->T_OUT(GLASS_2)->T_IN(GLASS_3)->R_INT(GLASS_3)
            INTERSECT    GLASS_3           GLASS_3           T_OUT               8    1   5  1
            LEG          GLASS_3           TRANS-OUT         reverse_leg         9    1   6               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->T_OUT(GLASS_2)->T_IN(GLASS_3)->R_INT(GLASS_3)->T_OUT(GLASS_3)
            TERMINATION  GLASS_3           INFINITY          ray_escaped         9    1   6  1
            TERMINATION  GLASS_3           GLASS_3           bounces_exhausted   9    1   5  1
            SHADERS      GLASS_2           GLASS_3           transmission_model  9    0   4  1       1
            INTERSECT    GLASS_2           GLASS_3           R_EXT               9    0   4  1
            LEG          GLASS_3           SURF-REFLECT      reverse_leg         10   1   4               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->T_OUT(GLASS_2)->R_EXT(GLASS_3)
            TERMINATION  GLASS_3           INFINITY          ray_escaped         10   1   4  1
            SHADERS      GLASS_2           GLASS_2           transmission_model  10   0   3  1       1
            INTERSECT    GLASS_2           GLASS_2           R_INT               10   0   3  1
            LEG          GLASS_2           SUBSURF-REFLECT   reverse_leg         11   1   3               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->R_INT(GLASS_2)
            INTERSECT    GLASS_2           GLASS_2           T_OUT               11   1   3  1
            LEG          GLASS_2           TRANS-OUT         reverse_leg         12   1   4               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->R_INT(GLASS_2)->T_OUT(GLASS_2)
            TERMINATION  GLASS_2           INFINITY          ray_escaped         12   1   4  1
            TERMINATION  GLASS_2           GLASS_2           bounces_exhausted   12   1   3  1
            SHADERS      GLASS_1           GLASS_2           transmission_model  12   0   2  1       1
            INTERSECT    GLASS_1           GLASS_2           R_EXT               12   0   2  1
            LEG          GLASS_2           SURF-REFLECT      reverse_leg         13   1   2               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->R_EXT(GLASS_2)
            TERMINATION  GLASS_2           INFINITY          ray_escaped         13   1   2  1
            SHADERS      GLASS_1           GLASS_1           transmission_model  13   0   1  1       1
            INTERSECT    GLASS_1           GLASS_1           R_INT               13   0   1  1
            LEG          GLASS_1           SUBSURF-REFLECT   reverse_leg         14   1   1               CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               14   1   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         15   1   2               CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)->T_OUT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         15   1   2  1
            TERMINATION  GLASS_1           GLASS_1           bounces_exhausted   15   1   1  1
            SHADERS      CAM_1             GLASS_1           transmission_model  15   0   0  1       1
            INTERSECT    CAM_1             GLASS_1           R_EXT               15   0   0  1
            LEG          GLASS_1           SURF-REFLECT      reverse_leg         16   1   0               CAM_1->R_EXT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         16   1   0  1
            """
        assert_log_matches(scene, expected_log)


    @pytest.mark.transmission
    def test_three_refractions_failure(self, tmp_path, monkeypatch):
        """Three requested, two delivered: the chain stops at GLASS_2.

        GLASS_3 sits off the leg that leaves GLASS_2, so that leg escapes and
        GLASS_3 appears nowhere in the trace: two `T_IN`/`T_OUT` pairs, and the
        depth tops out at 4 where the success case reaches 6. Four
        `transmission_model` rows - two per glass crossed - are the whole of the
        light. The pixel is lit by the two glasses the light did cross.
        """
        scene = clamped_scene(tmp_path, monkeypatch, bounce_count=1)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="three_refractions_failure")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(1.4543, 0, -1.4258),
            radius=0.3,
            color=Vector(1, 1, 1)
        )

        glass1 = SphereElement(
            node_id="GLASS_1",
            center=Vector(0.35, 0, 2),
            radius=0.5,
            color=Vector(0.2, 0.4, 1.0),
            transparent=True,
            refractive_index=1.5,
            user_params={'specular': 0.8, 'n_s': 50}
        )

        glass2 = SphereElement(
            node_id="GLASS_2",
            center=Vector(0.7377, 0, 0.3864),
            radius=0.5,
            color=Vector(1.0, 0.5, 0.2),
            transparent=True,
            refractive_index=1.5,
            user_params={'specular': 0.8, 'n_s': 50}
        )

        glass3 = SphereElement(
            node_id="GLASS_3",
            center=Vector(2.2, 0, -1.0),
            radius=0.5,
            color=Vector(0.2, 1.0, 0.4),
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
        scene += glass1
        scene += glass2
        scene += glass3
        scene += camera
        scene.raytrace()

        assert pixel_is_illuminated(camera), \
            "The two glasses that were crossed must still light the pixel"

        expected_log = """
            ORIGIN       CAM_1             CAM_1             init_trace                      1
            LEG          CAM_1             START             reverse_leg         1    0   0               CAM_1
            INTERSECT    CAM_1             GLASS_1           T_IN                1    0   0  1
            LEG          GLASS_1           TRANS-IN          reverse_leg         2    0   1               CAM_1->T_IN(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               2    0   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         3    0   2               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)
            INTERSECT    GLASS_1           GLASS_2           T_IN                3    0   2  1
            LEG          GLASS_2           TRANS-IN          reverse_leg         4    0   3               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)
            INTERSECT    GLASS_2           GLASS_2           T_OUT               4    0   3  1
            LEG          GLASS_2           TRANS-OUT         reverse_leg         5    0   4               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->T_OUT(GLASS_2)
            CONTEXT      GLASS_2           LAMP_1            query_visibility    5    0   4  1
            TERMINATION  GLASS_2           INFINITY          ray_escaped         5    0   4  1
            SHADERS      GLASS_2           GLASS_2           transmission_model  5    0   3  1       1
            INTERSECT    GLASS_2           GLASS_2           R_INT               5    0   3  1
            LEG          GLASS_2           SUBSURF-REFLECT   reverse_leg         6    1   3               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->R_INT(GLASS_2)
            INTERSECT    GLASS_2           GLASS_2           T_OUT               6    1   3  1
            LEG          GLASS_2           TRANS-OUT         reverse_leg         7    1   4               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->R_INT(GLASS_2)->T_OUT(GLASS_2)
            TERMINATION  GLASS_2           INFINITY          ray_escaped         7    1   4  1
            TERMINATION  GLASS_2           GLASS_2           bounces_exhausted   7    1   3  1
            SHADERS      GLASS_1           GLASS_2           transmission_model  7    0   2  1       1
            INTERSECT    GLASS_1           GLASS_2           R_EXT               7    0   2  1
            LEG          GLASS_2           SURF-REFLECT      reverse_leg         8    1   2               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->R_EXT(GLASS_2)
            TERMINATION  GLASS_2           INFINITY          ray_escaped         8    1   2  1
            SHADERS      GLASS_1           GLASS_1           transmission_model  8    0   1  1       1
            INTERSECT    GLASS_1           GLASS_1           R_INT               8    0   1  1
            LEG          GLASS_1           SUBSURF-REFLECT   reverse_leg         9    1   1               CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               9    1   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         10   1   2               CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)->T_OUT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         10   1   2  1
            TERMINATION  GLASS_1           GLASS_1           bounces_exhausted   10   1   1  1
            SHADERS      CAM_1             GLASS_1           transmission_model  10   0   0  1       1
            INTERSECT    CAM_1             GLASS_1           R_EXT               10   0   0  1
            LEG          GLASS_1           SURF-REFLECT      reverse_leg         11   1   0               CAM_1->R_EXT(GLASS_1)
            TERMINATION  GLASS_1           INFINITY          ray_escaped         11   1   0  1
            """
        assert_log_matches(scene, expected_log)


class TestTransmissionIsATint:
    """A wall's colour is a FACTOR on the light that crosses it, never a source.

    Both scenes use an index-matched element (`refractive_index` equal to the
    Scene's own index), so the chain is pure transmission - `t` is 1 at both walls,
    `r` is 0 and no reflection fork exists - and the pixel is exactly
    `colour * colour * source_colour`: one tint per wall and nothing else. That
    makes the arithmetic legible, which is the point: these two tests are about what
    the tint DOES, and the log beside them is the same ten rows in both.

    An index-matched wall also bends nothing, so the ray debugger draws these two
    traces as a straight line through the glass (measured deviation 0.000 degrees,
    against 16.6 degrees for the same geometry at `refractive_index=1.5`). That is
    the geometry these tests need, not a missing refraction: Snell's law is an
    equality when the indices on the two sides of a wall are the same.
    """

    @pytest.mark.transmission
    def test_a_filter_that_absorbs_the_only_source_renders_black(self, tmp_path):
        """A pure-red lamp behind a glass that passes no red: lit trace, black pixel.

        A glass of (0, 0.2, 0) under a lamp of (1, 0, 0) multiplies to zero in every
        channel - a green filter has nothing to pass, and that is the physics, not a
        bug. THE LOG IS THE LIT LOG, row for row: light crosses both walls, so both
        tints run and both are recorded, and each is a term of the pixel sum that
        happens to be zero. A `SHADERS` row is a term of the sum, not a promise that
        the sum is bright.
        """
        scene = traced_scene(tmp_path)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="filter_absorbs_only_source")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(1.115, 0, 0.286),
            radius=0.3,
            color=Vector(1, 0, 0)
        )

        glass1 = SphereElement(
            node_id="GLASS_1",
            center=Vector(0.35, 0, 2),
            radius=0.5,
            color=Vector(0, 0.2, 0),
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
            SHADERS      CAM_1             GLASS_1           transmission_model  3    0   0  1       0
            """
        assert_log_matches(scene, expected_log)

        pixel = np.array(camera._reverse_trace_data.components())[:, 0]
        assert np.allclose(pixel, 0.0), \
            ("the glass passes no red, so the red lamp's light is absorbed at the "
             "first wall: the pixel is black, and the log above says why")
        assert not pixel_is_illuminated(camera), \
            "a filter that absorbs the only source must leave the pixel dark"


    @pytest.mark.transmission
    def test_a_broadband_source_renders_the_tinted_chain(self, tmp_path):
        """The same geometry under warm white: pixel == colour^2 * source_colour.

        (0.2, 0.4, 1.0)^2 * (1.0, 0.9, 0.8) = (0.04, 0.144, 0.8). The green channel
        carries the lamp's own green THROUGH the glass, tinted twice, and that is the
        term a monochrome source gave the scene no spectrum to make. The composition
        the refraction examples run on, pinned as arithmetic.
        """
        scene = traced_scene(tmp_path)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        # scene.attach_ray_debugger(path="./results", filename="broadband_source_tinted_chain")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(1.115, 0, 0.286),
            radius=0.3,
            color=Vector(1.0, 0.9, 0.8)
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

        assert pixel_is_illuminated(camera), \
            "a source with spectrum in the glass's passband must light the pixel"

        pixel = np.array(camera._reverse_trace_data.components())[:, 0]

        assert np.allclose(pixel, np.array([0.04, 0.144, 0.8])), \
            ("one tint per wall, times the source's own colour: "
             "pixel == colour^2 * source_colour")

    @pytest.mark.transmission
    def test_two_volumes_in_series_tint_every_wall_once(self, tmp_path):
        """Two glasses one behind the other: four walls, four tints, one product.

        Index-matched again, so the ray flies straight through all four walls and
        the pixel is arithmetic a reader can do by eye. Each wall contributes its
        colour once - two walls per volume, so each colour is squared - each volume
        contributes Beer-Lambert attenuation over the chord the ray cuts through it,
        and the lamp is white so it contributes 1:

            pixel = colour1^2 * colour2^2 * exp(-absorbance * (chord1 + chord2))
                  = (0.2, 0.4, 1.0)^2 * (1.0, 0.5, 0.25)^2 * exp(-0.5 * 1.597)
                  ~ (0.018, 0.018, 0.028)

        Two volumes ask for the log contract at depth: four `T_IN`/`T_OUT` pairs in
        order, four `transmission_model` rows, and the path string growing one wall
        at a time. `multi_volume_transmittance.py` prints this same product for one,
        two and three balls; this pins it.
        """
        scene = traced_scene(tmp_path)
        # ray debugger - uncomment to view this trace (see module docstring; one test at a time, -s)
        scene.attach_ray_debugger(path="./results", filename="two_volumes_in_series")

        source = IsotropicSource(
            node_id="LAMP_1",
            center=Vector(0, 0, 0),
            radius=0.3,
            color=Vector(1, 1, 1)
        )

        glass1 = SphereElement(
            node_id="GLASS_1",
            center=Vector(0, 0, 2),
            radius=0.4,
            color=Vector(0.2, 0.4, 1.0),
            transparent=True,
            refractive_index=1.0,
            user_params={'specular': 0.0, 'n_s': 50, 'absorbance': 0.5}
        )

        glass2 = SphereElement(
            node_id="GLASS_2",
            center=Vector(0, 0, 0.9),
            radius=0.4,
            color=Vector(1.0, 0.5, 0.25),
            transparent=True,
            refractive_index=1.0,
            user_params={'specular': 0.0, 'n_s': 50, 'absorbance': 0.5}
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
        scene += glass2
        scene += camera
        scene.raytrace()

        expected_log = """
            ORIGIN       CAM_1             CAM_1             init_trace                      1
            LEG          CAM_1             START             reverse_leg         1    0   0               CAM_1
            INTERSECT    CAM_1             GLASS_1           T_IN                1    0   0  1
            LEG          GLASS_1           TRANS-IN          reverse_leg         2    0   1               CAM_1->T_IN(GLASS_1)
            INTERSECT    GLASS_1           GLASS_1           T_OUT               2    0   1  1
            LEG          GLASS_1           TRANS-OUT         reverse_leg         3    0   2               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)
            INTERSECT    GLASS_1           GLASS_2           T_IN                3    0   2  1
            LEG          GLASS_2           TRANS-IN          reverse_leg         4    0   3               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)
            INTERSECT    GLASS_2           GLASS_2           T_OUT               4    0   3  1
            LEG          GLASS_2           TRANS-OUT         reverse_leg         5    0   4               CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)->T_IN(GLASS_2)->T_OUT(GLASS_2)
            CONTEXT      GLASS_2           LAMP_1            query_visibility    5    0   4  1
            TERMINATION  GLASS_2           INFINITY          ray_escaped         5    0   4  1
            SHADERS      GLASS_2           GLASS_2           transmission_model  5    0   3  1       1
            SHADERS      GLASS_1           GLASS_2           transmission_model  5    0   2  1       1
            SHADERS      GLASS_1           GLASS_1           transmission_model  5    0   1  1       1
            SHADERS      CAM_1             GLASS_1           transmission_model  5    0   0  1       1
            """
        assert_log_matches(scene, expected_log)

        assert pixel_is_illuminated(camera), \
            "a chain of four transmitting walls must light the pixel"

        pixel = np.array(camera._reverse_trace_data.components())[:, 0]

        # Derive the expectation rather than paste it. The 1x1 grid's one pixel sits
        # at the screen's CORNER, so the ray runs a hair off the balls' shared axis
        # and each chord is a shade under the diameter 2R. Take the ray the trace
        # actually flew, exactly as `Camera._compute_initial_ray_directions` builds
        # it: the pixel's offset from the camera position, with the pointing
        # direction's z added to that OFFSET (not to the pixel's absolute z).
        origin = Vector(camera.pixels.x[0], camera.pixels.y[0], camera.pixels.z[0])
        offset_from_position = origin - camera.position
        ray = Vector(offset_from_position.x,
                     offset_from_position.y,
                     offset_from_position.z + camera.pointing_direction.z).norm()

        tint = np.array([1.0, 1.0, 1.0])
        for glass in (glass1, glass2):
            offset = (glass.center - origin).cross(ray, normalize=False).magnitude()
            chord = 2 * max(glass.radius ** 2 - offset ** 2, 0.0) ** 0.5
            tint = tint * np.array([glass.color.x, glass.color.y, glass.color.z]) ** 2 \
                       * np.exp(-glass.absorbance * chord)

        assert np.allclose(pixel, tint, rtol=1e-4), \
            ("transmittance composes through volumes: every wall tints once, "
             "every volume attenuates once over its own chord")


