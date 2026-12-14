# luminous

An object-oriented ray trace library with a scriptable API. See repo `https://github.com/phillip-at-work/luminous-examples` to explore the most up-to-date features.

## Running Tests

```bash
# Normal mode: simple list of tests with pass/fail
./run_tests.sh

# Debug mode: shows print statements even when tests pass
./run_tests.sh --debug

# Coverage report
./run_tests.sh --coverage
```

## Reverse Raytrace

- Intended largely as a debug feature to confirm that scene elements are place appropriately
- Fresnel governs a transparent wall: each fork of a surface carries its share of what
  the surface gathers, `r` for the reflection and `t` for the transmission, and past
  the critical angle the wall reflects everything - `t` is 0 and the exit fork is not
  taken. An OPAQUE element has no refractive index in this framework, so a reflection
  off it carries all of the light it gathers; its look is the surface model's job.
- The trace still spends an arbitrary counter to bound the tree (`BOUNCE_COUNT`,
  `MAX_TRANSMISSION_DEPTH`), but intensity now diminishes by `r` and `t` at each
  transparent wall, so a chain of n panes of glass is tinted 2n times - once at
  every wall it crosses - as glass does.
- A detector model belongs to a TRANSITION, not to a surface, and
  `src/state_machine/state-tabulation.md` is the table that says which: a `Reflect`
  transition carries the Reflection shader and a `Transmit` transition the
  Transmission shader. A volume crossed straight is TWO `Transmit` transitions -
  `T_IN` and `T_OUT` - so it is tinted twice, once at each wall, and a traversal of
  n elements carries 2n `transmission_model` rows.
- And a transition the table does not offer is not taken, so it forks no leg and
  runs no model: an index-matched wall (`r` is exactly 0) offers no `Reflect`, and a
  volume less dense than the medium around it offers `Reflect (TIR)` at the wall a
  ray ENTERS - past the critical angle no transmitted direction exists to trace.
  See `tests/test_reverse_trace_forks.py`.
- Every detector model runs only on a trajectory that reaches a source, so every
  `SHADERS` row of the trace log is a term of the pixel sum - see Trace Log below.
- The proof a wall shades on is that the chain on the far side of it ENDED AT a
  source - `RayContribution.reached_source` - not that radiance of nonzero value
  arrived. The difference is a colour: a tint is a FACTOR, so a source and a wall must
  share spectrum, and a pure-red source behind a glass that passes no red has a
  complete chain and a transmitted radiance of exactly zero. Both walls still tint and
  still log their row, because a term of the sum is allowed to be zero and a missing
  transition is not: a volume crossed straight is two `transmission_model` rows in
  that scene too. `tests/test_reverse_trace_refraction.py::TestTransmissionIsATint`
  pins the pair (black pixel, unchanged log) and the arithmetic `colour^2 *
  source_colour`; it is why every example's source is broadband.
- Transmittance COMPOSES across volumes. N index-matched balls in a row are 2N
  `transmission_model` rows, and the pixel is `product(colour^2) * exp(-absorbance *
  chord)` - one tint per wall, one Beer-Lambert factor per volume over the chord the
  ray cuts inside it, the coefficient set by `user_params={'absorbance': a}`. A
  volume's entering wall tints at path 0, its exit wall carries the whole chord; both
  rows are written. `TestTransmissionIsATint::test_two_volumes_in_series_tint_every_
  wall_once` pins four walls of two volumes, and the examples repo's
  `multi_volume_transmittance.py` prints that product for 1, 2 and 3 balls and paints
  the chain against a lit wall.
- The one place the reverse tracer gates on radiance rather than on a reached source
  is the reflection of a bounce's gathered light, whose VALUE is that radiance: where
  the leg carried none, the shading is worth nothing and no row is written. Making the
  highlight of a source seen BY a reflection leg a term of its own is roadmap 14.
- Cannot image sources. e.g., sources in the detector's view are invisible
- Does support simultaneous reflection and transmission for transparent volumes

## Trace Log

`Scene` records the traversal it performs - one row per decision - as an aligned
table. The log file IS that table: the same bytes in the file, on the terminal, and
in the rows the tests assert against. There is no second format to turn on.

Logging is off by default (`log_level=logging.CRITICAL`), and the tracer checks the
level before it builds a row, so a scene that does not log pays nothing for the
feature. The log file is truncated when the `Scene` is created, so the file is
exactly the trace of that scene, not an append log of every run.

```python
import logging
from src.math.vector import Vector
from src.scene.scene import Scene
from src.element.element import SphereElement
from src.element.source import IsotropicSource
from src.element.detector import Camera
from src.utilities.logconfig import TERMINATION, SHADERS, read_log_table

scene = Scene(log_level=logging.DEBUG, log_file="./results/luminous.log")
scene += IsotropicSource(node_id="SUN", center=Vector(0, 6, 1), radius=0.05, color=Vector(1, 0, 0))
scene += Camera(node_id="CAMERA", width=500, height=500, position=Vector(0, 1, 0),
                pointing_direction=Vector(0, 0, 1), screen_width=1e-6, screen_height=1e-6)
scene += SphereElement(node_id="GLASS_1", center=Vector(0, 0.999999, 3), radius=0.5e-6,
                       color=Vector(0, 0.2, 0), refractive_index=1.5, transparent=True,
                       user_params={'specular': 0.25, 'n_s': 10})
scene.raytrace()

scene.show_trace()                        # the whole table, printed
scene.show_trace(types=[TERMINATION])     # filtered by TYPE token

text = read_log_table(scene.log_file,     # the same text, as a string
                      types=[SHADERS])
```

The same reader is a CLI over any log file, no API involved:

```bash
python -m src.utilities.logconfig ../results/luminous.log --types TERMINATION
```

The file is written in the order the ray tree is walked, so the same rows read two
ways. A trajectory - one root-to-leaf path, what a reader means by "a ray path" - is
recovered from the `path:` breadcrumb and that order, which is how grouping costs the
file nothing: no column is added, and an asserted log never has to be re-laid.

```python
scene.show_trajectories()   # one block per detector, one line per ray path
```

```bash
python -m src.utilities.logconfig ../results/luminous.log --trajectories
```

```text
CAM_1  1 shader term(s), 3 trajector(ies), 6 leg(s)
  CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)                  end          rays 1  shaders 0
  CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)->T_OUT(GLASS_1)  ray_escaped  rays 1  shaders 0
  CAM_1->R_EXT(GLASS_1)                                 ray_escaped  rays 1  shaders 0
```

`tests/test_log_trajectories.py` pins the reader, and `trajectory_clusters` is its
API: breadcrumbs, depth, outcome (`end`, `ray_escaped`, `bounces_exhausted`,
`transmit_budget_exhausted`), the rays of each leg, and the models that ran there.

The opening rows of a real 250,000-ray trace - 238 rows in the file - and its first
termination:

```text
TYPE         from              target            action              hop  b   d  n       src  path
ORIGIN       CAMERA            CAMERA            init_trace                      250000
LEG          CAMERA            START             reverse_leg         1    0   0               CAMERA
CONTEXT      CAMERA            SUN               query_visibility    1    0   0  250000
TERMINATION  CAMERA            INFINITY          ray_escaped         1    0   0  236126
```

`from:` answers "where did this leg most recently originate?" and `target:` answers
"which surface or object did this iteration occur on?". With `TYPE` and `action`
those four identify a single decision in the path, which is what makes the file
diffable line-for-line.

Both name a node by its `node_id`, which is a **required** constructor argument for
every `Element`, `Source` and `Detector`:
`Camera(node_id="CAMERA", ...)`, `SphereElement(node_id="GLASS_1", ...)`. Nothing
mints a name on your behalf, so the tokens in a log are the tokens of the program that
wrote it. An id is validated by `validate_node_id` (`src/utilities/logconfig.py`,
beside the format it protects): letter-initial, then letters, digits, `_`, `-`,
because the characters that carry structure in `path` - `>`, `(`, `)`, `=` - cannot
appear in an id. It must be unique within a `Scene` - `path` is parsed to recover the
node a leg departed from, so two nodes sharing an id would resolve a hop to the wrong
object.

- `n:` is how many rays a row describes. A record covers a whole ray mask, not one
  ray, which is why tracing 250,000 pixels is ~240 rows and not 250,000.
- `src:` is how many sources are visible from that vertex, so `src: 0` is shadow -
  the answer to "is this surface lit from here?" without reading the path.
- A `SHADERS` row is a term of the pixel sum. A detector model is called only on a
  trajectory that reaches a source: `emission_model` at the sensor's own `End` vertex,
  `reflection_model` at a surface that is lit or that brought light back,
  `transmission_model` at each wall light crosses - a volume crossed straight is
  tinted at both of them, the tabulation's pair of `Transmit` transitions. A leg that
  finds no source is traced, logged, and runs no model - geometry the tree walked, and
  nothing more. On a shader row, `src:` counts the terms that one call shades at once,
  and a term is allowed to be ZERO: a Fresnel weight of 0, or a tint of a light the
  wall absorbs, is still a transition the table says was taken, and the row says so.

- A blank cell is a field that record omitted; `0` is a value and is printed. A blank
  `src:` means the row says nothing about visibility, `src: 0` means it says shadow.
- `hop:`, `b:`, `d:` are the budgets being spent: the global recursion counter,
  bounce depth, and transmission depth inside transparent volumes.
- `path` is a breadcrumb of the traversals that produced the row, and is never
  truncated - it is the traversal record.

Where the details live, and why they are split:

- **What each row means** - the row-by-row legend of the `TYPE` vocabulary,
  including why `emission_model` fires only on the `START` leg - is the module
  docstring of `tests/test_reverse_trace.py`, beside the known sequences it
  explains.
- **How the format is built** - the rules that keep a row's bytes dependent only on
  that row (widths declared in `LOG_COLUMNS`, never measured from the data; `path`
  last and unbounded; nothing truncated; every line `rstrip`-ed; a blank cell is an
  omitted field, never a zero) - is the module docstring of
  `src/utilities/logconfig.py`. The same module reads a log back as trajectories
  (`trajectory_clusters`, `format_trajectories`), grouping by the breadcrumb and the
  trace order, and adds no column to do it.
- **An end-to-end example** is `refraction_example_mini.py` in the examples repo: it
  traces at `DEBUG` and prints the terminations, and writes `results/luminous.log`.
- **Depth in the breadcrumb** is `multi_volume_transmittance.py`, also in the examples
  repo: its second scene traces the same chain at 1, 2 and 3 balls, so the `path`
  grows by one wall per volume and the `d:` column climbs to 2N.

Column widths are deliberately not repeated here. They move whenever a token is
renamed, and a duplicated table goes stale on the first rename - the declared
widths in `LOG_COLUMNS` are the only authority. The tests assert these rows
verbatim, so changing a width means re-laying the expected rows in
`tests/test_reverse_trace.py`.

`VERBOSE_LOG_FORMAT` (pass `log_format=` to `setup_logging`) prefixes wall-clock
time onto each row. Its prefix shifts every column off its declared offset, so it is
for reading with the eye only, never for a log a test asserts against.

# TODO roadmap (priority where numbered)
0) DONE. add optional raydebugger as null pattern to map rays with vtk
1) DONE. add raydebugger rays from detector to elements, elements to source
2) DONE. allow rays to both transmit and reflect
3) real spectral model, e.g., sources can model any broadband spectrum (currently rgb)
4) DONE. support for multiple sources
5) DONE. support for multiple detectors
6) DONE. abstract color model from Scene to Detector ABC
7) multi-thread or multi-process support for multiple detectors
8) add support for specific source ray geometries (standard parameterized implementations for laser, isotropic source, etc.)
9) reformulate ray trajectories from detector such as to assume a pinhole or lens assembly (currently transmits along the normal). `Camera._compute_initial_ray_directions` adds only `pointing_direction.z` to the pixel's OFFSET from the camera position, so a camera pointing along x aims its fan along z, and `Laser._compute_initial_ray_directions` shares the quirk. Every example aims along z, so nothing in the suite or the examples shows it
10) gate the FORWARD trace's detector models on the reverse trace's `RayContribution` protocol: a model must not run on a trajectory that reaches no source, and `_transmission_model` must tint light the forward trace carries rather than mint it. It is also stale in shape: it calls `_transmission_model(element, start_point, intersection_point, hit)`, four arguments to the ABC's six (the chain's `End` sources and the arriving radiance are now required), and it must call the model at EACH of its two transmission hops, not once per surface - no example and no test exercises the forward trace, so this is unverified code
11) remove the duplicate visibility query: a leg's `End` answer is computed at its own vertex and the parent re-asks it for the direct-illumination reflection at the same point, which the vetted logs of `tests/test_reverse_trace.py` pin as two `CONTEXT` rows
12) Fresnel for opaque elements: they carry no refractive index in this framework, so their reflection weight is 1 and their absorption is the surface model's job
13) index the logged states by `End`: every `SHADERS` row is already gated on reaching an `End` vertex, so give it that vertex's identity - the `node_id`(s) of the source(s) whose light the term carries, so a scene with more than one `End` is legible from the log. `SHADERS` rows are the only rows that need it, and every pinned log that carries one (including the vetted module) must be re-baselined with it
14) the specular highlight of a source seen BY a reflection leg. A leg that reaches a
    source at a bounce vertex carries its VISIBILITY, not its radiance - the Emission
    shader belongs to the sensor's `End` vertex alone - so the bounce term, weighted by
    the radiance the leg carried, is 0 where the leg only saw the source. The term is a
    second shading call on the leg's SOURCE list, as the direct-illumination branch
    makes at the surface's own vertex. It adds a `reflection_model` row per lit
    reflection leg, so every pinned log must be re-baselined with it
- add optional ray time of flight model

- atmospheric models/ media in aggregate
- a visibility query that TRANSMITS: `CONTEXT query_visibility` asks only whether a source is SEEN, so a transparent element casts a shadow as black as an opaque element's - glass shadows like metal, with no tint and no refraction on the way to the lamp. `multi_volume_transmittance.py` paints it: each ball's hard disc on the wall, and with one lamp on the axis every ball turns the wall patch behind itself fully black
- add triangular mesh elements (arbitrary closed polygons, possibly as STLs)
- DONE. Camera object basic refraction and reflection model
- add Lens element defined by two radii and center thickness
- add raytrace animation option for detectors, elements, and sources. to support time-functional emissions (radar).
- add concrete implementation for PowerMeter (Detector ABC)
- polarization model for sources
- permit Detector to accept a lens assembly argument (Detector should be capable of tracing rays w/o a lens)
- add STL filetype saving for ray debugger
- allow ray debugger to plot elements as well as rays (currently)
- basic source and detector model for dipole antenna (radar)
- DONE. hard code frasnel equations into Scene. assumes unpolarized sources when polarization not specified. (the reverse trace now multiplies each fork of a transparent wall by `r`/`t` and honours total internal reflection; polarization is still assumed unpolarized)