"""Shared scaffolding for the reverse-trace tests.

Every reverse-trace test is a geometry question with a log answer. The scene is
traced with `logging.DEBUG` into a per-test file, and that file must match,
verbatim, the known sequence of records pasted into the test that traces it.
Two things follow:

- A semantic error - a label that resolves to the wrong element, a context query
  that never fires, a shader fired at the wrong vertex, a path that dies
  silently - fails the test, not merely the pixel value.
- A developer reading a failure sees the whole actual trace against the whole
  known sequence, and can tell which line diverges, and so whether the scene
  geometry or the tracer is at fault.

Records carry no geometry floats, no timestamps and no array content, so an
expectation is byte-stable. The vocabulary of the `TYPE` column is declared in
`src/utilities/logconfig.py`; the traversal tags on an `INTERSECT` record are
`R_EXT` (reflection off the outside of a volume), `R_INT` (reflection off the
inside wall), `T_IN` (transmission into a volume) and `T_OUT` (transmission out).

What a `SHADERS` record means
-----------------------------
A detector model runs ONLY on a trajectory that reaches a source: `emission_model`
at the sensor's own `End` vertex, `reflection_model` at a surface that is lit or
that brought light back, `transmission_model` at a wall that light is crossing.
A model belongs to a TRANSITION, per `src/state_machine/state-tabulation.md`: a
volume crossed straight is two `Transmit` transitions - `T_IN` in, `T_OUT` out -
so it is tinted at both walls and contributes two `SHADERS` rows, and a chain of n
elements carries 2n of them. So the `SHADERS` records of a trace are exactly the
terms summed into the data set, and a leg that never finds a source is traced and
logged with no model at all. The `src:` column counts the terms one call shades at
once. A test that sees a `SHADERS` row it cannot account for as light has found a
bug, not a quirk - and so has one whose row count is not two per element crossed.
A term is allowed to be ZERO: the gate is that the chain ENDED AT a source, not that
the light which arrived is bright, so a source whose spectrum a wall absorbs still
tints both walls, at zero - see
`tests/test_reverse_trace_refraction.py::TestTransmissionIsATint`.

Why some scenes clamp the bounce budget
---------------------------------------
`Scene` forks a leg at every surface a ray strikes. A transparent element forks
a transmission pair *and* a reflection leg, and a leg inside a volume forks
again at the far wall - one bounce and one exit leg per level, and a shader record
only where the leg finds light - down to `BOUNCE_COUNT`, which is 10 in production. One transparent sphere
therefore produces several dozen records and a chain of them several hundred,
which is more log than a geometry test can carry.

`clamped_scene` installs a small budget with `monkeypatch` for the tests that
transmit. It shortens the tree and touches no geometry: the transmission chain
under test is complete, and every leg that is cut short says so in the log with
a `bounces_exhausted` record, so the truncation is visible rather than silent.
The reflection-only tests need no clamp - their trees are shallow by
construction.
"""

import logging

from src.element.detector import Camera
from src.scene.scene import Scene
from src.utilities.logconfig import read_log_lines


def pixel_is_illuminated(camera: Camera) -> bool:
    """
    Check if a 1x1 camera pixel received any light.

    Args:
        camera: Camera with 1x1 resolution

    Returns:
        True if pixel has non-zero intensity, False otherwise
    """
    data = camera._reverse_trace_data

    if any(arr.size > 1 for arr in (data.x, data.y, data.z)):
        raise ValueError("Sensor data should be 1-dimensional. Ensure sensor has 1 pixel only.")

    return bool((data.x[0] > 0) or (data.y[0] > 0) or (data.z[0] > 0))


def traced_scene(tmp_path, index_of_refraction: int = 1) -> Scene:
    """
    A reverse-tracing scene that records every step to a per-test log file.

    The log is the pass-fail criterion of these tests: `Scene.__init__` attaches
    a `DEBUG` file handler, so every hop, context query, shader emission and
    termination the tracer makes is written down for `assert_log_matches` below.

    Args:
        tmp_path: pytest's per-test temporary directory
        index_of_refraction: the index of the medium filling the Scene (air, 1).
            A scene whose elements are NOT denser than this total-reflects at
            their ENTRANCE walls - the tabulation's `Reflect (TIR)` row - which
            is what the fork tests need.

    Returns:
        A Scene logging to `<tmp_path>/trace.log`
    """
    return Scene(reverse_trace=True, index_of_refraction=index_of_refraction,
                 log_level=logging.DEBUG, log_file=str(tmp_path / "trace.log"))


def clamped_scene(tmp_path, monkeypatch, bounce_count: int, index_of_refraction: int = 1) -> Scene:
    """
    A reverse-tracing scene whose reflection budget is clamped for readability.

    The tracers read `BOUNCE_COUNT` from `src.scene.limits` at trace time, so
    patching the module attribute bounds the recursion for this test only -
    pytest restores it afterwards. See the module docstring for why a
    transmitting scene needs this.

    Args:
        tmp_path: pytest's per-test temporary directory
        monkeypatch: pytest's monkeypatch fixture
        bounce_count (int): reflection budget to install for this test
        index_of_refraction: the index of the medium filling the Scene

    Returns:
        A Scene logging to `<tmp_path>/trace.log`, traced with the clamped budget
    """
    monkeypatch.setattr("src.scene.limits.BOUNCE_COUNT", bounce_count)
    return traced_scene(tmp_path, index_of_refraction=index_of_refraction)


def assert_log_matches(scene: Scene, expected_log: str) -> None:
    """
    Assert the trace log is exactly the known sequence of records.

    Compares every record, in order, field for field - not a substring, not a
    sample of stages. On failure both traces are printed in full so the
    diverging line, and so which of the geometry and the tracer is at fault,
    can be read off directly.

    Args:
        scene: Scene whose `raytrace()` has already been called
        expected_log: the known sequence, one record per line
    """
    actual = "\n".join(read_log_lines(scene.log_file))
    expected = "\n".join(line.strip() for line in expected_log.strip().splitlines())
    assert actual == expected, (
        "the trace log does not match the known sequence\n"
        f"--- actual trace ({scene.log_file}) ---\n{actual}\n"
        f"--- known sequence ---\n{expected}"
    )
