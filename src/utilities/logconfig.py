"""Trace logging for luminous: a deterministic record of ray traversals.

The log file IS a table - the same layout for the file, the terminal and the
tests. Header row, then one aligned row per record, at offsets declared in
`LOG_COLUMNS`:

    TYPE         from             target                 action
    ORIGIN       CAM_1            CAM_1                  init_trace
    LEG          CAM_1            START                  reverse_leg
    TERMINATION  MIRROR_1         INFINITY               ray_escaped

`from:` answers "where did this ray leg originate most recently?" and `target:`
answers "which surface or object did this iteration occur on?". Together with
TYPE and `action` those four fields identify a single decision in the path
trace.

`DEFAULT_LOG_FORMAT` is `%(message)s`: the `asctime` / `name` / `levelname`
prefix is boilerplate in a single-purpose trace file (every line is DEBUG, every
line comes from `luminous.src.*`) and a timestamp is non-deterministic, which
makes byte-for-byte log assertions impossible. Pass `VERBOSE_LOG_FORMAT` to get
the clock back for live debugging, accepting that its prefix breaks the offsets.

The log file is truncated when the logger is set up, so the file is exactly the
trace of the Scene that created it, not an append log of every run.

The file is written in the order the ray tree is walked, so a trajectory - one
root-to-leaf path of that tree, which is what a reader means by "a ray path" - is
a reading of the table rather than a row in it. `trajectory_clusters` groups rows
by the `path:` breadcrumb and that order, `format_trajectories` renders the
grouping as one block per detector, and `python -m src.utilities.logconfig
<log_file> --trajectories` prints it. Nothing is added to the file to make this
possible: a log a test asserts byte for byte cannot grow a column.
"""

import logging
import re
import sys

import numpy as np

# --- TYPE vocabulary --------------------------------------------------------
# The `TYPE:` token separates what kind of thing happened. `ORIGIN`/`LEG`/
# `TERMINATION` describe the ray life-cycle, `CONTEXT` records a geometry query
# (which light is visible from here), `INTERSECT` records the traversal a ray
# fork took at a surface, and `SHADERS` records a detector model being scheduled
# for that same surface. `CONTEXT`/`SHADERS` pairs share a leg and differ only in
# `action:`, which is what makes a log readable as a sequence.

ORIGIN = "ORIGIN"            # the root vertex of a trace, at a detector (or source)
LEG = "LEG"                  # entry into one recursion - one ray leg
CONTEXT = "CONTEXT"          # visibility / connectivity query result
INTERSECT = "INTERSECT"      # a ray fork was taken at a surface
SHADERS = "SHADERS"          # a detector model was scheduled
TERMINATION = "TERMINATION"  # a leg ended without forking further

# --- traversal tags (the `action:` of an INTERSECT record) ------------------

R_EXT = "R_EXT"  # reflection off the outside surface of a volume
R_INT = "R_INT"  # reflection off the interior wall of a volume (ray stays inside)
T_IN = "T_IN"    # transmission into a volume
T_OUT = "T_OUT"  # transmission out of a volume

# `target:` sentinel for a TERMINATION record where no surface is involved.
INFINITY_TARGET = "INFINITY"

# --- record layout ---------------------------------------------------------
# The one format for the file, the terminal and the tests. The rules that keep a
# row's bytes dependent only on that row are in the module docstring; they are not
# restated below.

PATH_SEPARATOR = "->"

# (column, width), left to right. Every width is the longest token the column can
# meet: `TERMINATION` (11), `SUBSURF-REFLECT` (15), `transmission_model` (18), `n`
# up to 250000 (6). The sentinel tokens `scene.py` emits were shortened to fit -
# `SURF-REFLECT`, `SUBSURF-REFLECT`, `TRANS-IN`, `TRANS-OUT`, `bounces_exhausted` -
# because a column is only as narrow as its longest word. `from`/`target` are 16
# because a `node_id` is developer-issued and bounded only by `NODE_ID_PATTERN`, so
# no length can be promised; 16 covers the ids the examples and tests use.
LOG_COLUMNS = (
    ("TYPE", 11),
    ("from", 16),
    ("target", 16),
    ("action", 18),
    ("hop", 3),
    ("b", 2),
    ("d", 1),
    ("n", 6),
    ("src", 3),
)

PATH_COLUMN = "path"
MESSAGE = "MESSAGE"
LOG_GUTTER = "  "
TRACE_TYPES = (ORIGIN, LEG, CONTEXT, INTERSECT, SHADERS, TERMINATION, MESSAGE)
PACKAGE_ROOT = (__package__ or "").split(".")[0]

# Compact record: the state line is the whole line. Deterministic, so it can be
# asserted against verbatim.
DEFAULT_LOG_FORMAT = "%(message)s"

# Opt-in formatter for live debugging, where wall-clock time is useful. Its
# prefix breaks the column offsets, so use it for the eye only, never for a log
# a test asserts against.
VERBOSE_LOG_FORMAT = "%(asctime)s.%(msecs)03d %(levelname).1s %(message)s"
VERBOSE_LOG_DATE_FORMAT = "%H:%M:%S"


def _cell(value) -> str:
    """One column's text: an absent column is blank, a number is its digits.

    0 is written as '0' - `src: 0` is shadow and `d: 0` is a depth of zero - so a
    zero never reads as an omitted field.
    """
    return "" if value is None else str(value)


def format_row(values) -> str:
    """Lay one record out at the declared offsets, and `rstrip` it.

    Args:
        values (dict): column name -> value. An absent column is blank; a 0 is '0'.

    A value wider than its column is written in full, per the module docstring's
    rules; trailing padding is stripped, so a row that ends early is simply shorter.
    """
    cells = [_cell(values.get(name)).ljust(width) for name, width in LOG_COLUMNS]
    line = LOG_GUTTER.join(cells) + LOG_GUTTER + _cell(values.get(PATH_COLUMN))
    return line.rstrip()


# First line of every table: the column names at the offsets they name.
HEADER_LINE = format_row({name: name for name, _ in LOG_COLUMNS} | {PATH_COLUMN: PATH_COLUMN})


def type_of(line: str) -> str:
    """The TYPE token of a laid-out row, '' when the line carries none."""
    return line[:LOG_COLUMNS[0][1]].strip()


def is_state_line(line: str) -> bool:
    """True when `line` is a record already laid out at the declared offsets."""
    return type_of(line) in TRACE_TYPES


def setup_logging(level=logging.CRITICAL, log_format=DEFAULT_LOG_FORMAT, log_file=None):
    """Configure the package root logger, and by propagation every `luminous.*` child.

    Parameters:
        level (int): Level for this logger. `logging.DEBUG` turns the trace
            records on; `logging.CRITICAL` (the default) silences them.
        log_format (str): Record format. Defaults to `DEFAULT_LOG_FORMAT`
            ('%(message)s'), which keeps every line on the declared column
            offsets. `VERBOSE_LOG_FORMAT` adds a clock at the cost of them.
        log_file (str, optional): Path for a file handler, opened in 'w' mode so
            the file holds only this run's trace. Default is None (stream only).

    Every handler writes the one table format: `HEADER_LINE` before the first row,
    then one aligned row per record. There is no second presentation to turn on -
    the file, the terminal and a test's expectation are the same bytes.
    """
    logger = logging.getLogger(PACKAGE_ROOT)
    logger.setLevel(level)

    if logger.hasHandlers():
        logger.handlers.clear()

    handlers = [TableStreamHandler()]

    if log_file:
        handlers.append(TableFileHandler(log_file, mode="w", encoding="utf-8"))

    formatter = logging.Formatter(log_format, datefmt=VERBOSE_LOG_DATE_FORMAT)
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.propagate = False

    return logger


# --- node identity ----------------------------------------------------------
# A row names `from` and `target` by a `node_id`, so an id is not decoration: it is
# the vocabulary of the file. The table gives `path:` a grammar, and ids are written
# into it, so the characters that carry structure there cannot appear in an id: `>`,
# `(` and `)` delimit hops, `=` pairs with `key=value`, `|` separates the columns the
# CLI readers print, a space is indistinguishable from column padding, and a newline
# splits one record into two. Letter-initial keeps an id distinguishable from the
# numeric cells a reader slices out of the same row.
# Ids are length-unbounded, per the `from`/`target` note above: a row carrying a
# longer id stops aligning from that column on, and loses no data.
NODE_ID_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*")


def validate_node_id(value) -> str:
    """Return `value` as a printable node id, or raise at the site that invented it.

    Called by the `Element`, `Source` and `Detector` constructors, which are the only
    doors a `node_id` enters the framework through: nothing mints a name on the
    developer's behalf, so the tokens in a log are the tokens of the program that
    wrote it. Validation sits beside the format it protects, and fails at
    construction - the only place an omission can be fixed - rather than in a record
    nobody reads.
    """
    if not isinstance(value, str):
        raise TypeError(f"node_id must be a string, got {type(value).__name__}")
    if not NODE_ID_PATTERN.fullmatch(value):
        raise ValueError(
            f"invalid node_id {value!r}: must match {NODE_ID_PATTERN.pattern} - "
            "letter-initial, then letters, digits, '_' and '-'"
        )
    return value


def state_line(log_type, origin, target, action, hop=None, b=None, d=None, n=None, src=None, path=None) -> str:
    """Build one trace row: TYPE, from, target, action, then the budget counters.

    The four tokens are strings: `Scene` hands over a `node_id` for a scene object
    and a literal for everything else (`INFINITY_TARGET`, a `recursion_enum`). Each
    keyword lands in the column that shares its name and a None keyword is omitted;
    the vocabulary is closed, so a keyword naming no column raises at the call site.
    The counters are short keys so the row stays legible:

        hop (int)  self.counter, the ordinal of this recursion
        b   (int)  bounce count at this vertex
        d   (int)  transmission depth at this vertex
        n   (int)  rays in the mask this record describes (filled by `trace(mask=...)`)
        src (int)  sources in direct view from this vertex
        path(str)  the breadcrumb, last and unbounded (see `extend_path`)

    Prefer `trace()` over calling this directly: it guards on the log level.
    """
    values = {"TYPE": log_type, "from": origin, "target": target, "action": action,
              "hop": hop, "b": b, "d": d, "n": n, "src": src, "path": path}
    return format_row({key: value for key, value in values.items() if value is not None})


def trace(logger, log_type, origin, target, action, mask=None, **fields) -> None:
    """Emit one trace record, at zero cost when `logger` is not at DEBUG.

    `Scene` calls this at every decision point of a path trace. Because the
    default log level is CRITICAL, the guard matters: `state_line()` builds a
    string, and a `mask` reduction is numpy work, so building the record
    unconditionally would tax every trace for lines nobody reads.

    `mask` is the ray mask the record describes; its size is appended as the
    `n:` field, which keeps call sites short (`mask=hit` rather than
    `n=int(np.count_nonzero(hit))`) and defers the count behind the same guard.
    """
    if not logger.isEnabledFor(logging.DEBUG):
        return
    if mask is not None:
        fields["n"] = int(np.count_nonzero(mask))
    logger.debug(state_line(log_type, origin, target, action, **fields))


def extend_path(path: str, tag: str, node_id: str) -> str:
    """Append one hop to a breadcrumb: extend_path('CAM1', T_IN, 'LENS1') -> 'CAM1->T_IN(LENS1)'.

    Exactly ONE hop is appended per recursion, so the LAST hop of a breadcrumb is
    the surface the ray departed from most recently. Hops are tagged with the
    traversal that produced them (R_EXT / R_INT / T_IN / T_OUT), which makes the
    breadcrumb self-describing when it is logged on a LEG record.
    """
    return f"{path}{PATH_SEPARATOR}{tag}({node_id})"


def most_recent_origin(path: str) -> str:
    """The node the ray originated from most recently, as a bare `node_id`.

    'CAM1->R_EXT(MIRROR1)->R_EXT(MIRROR2)' -> 'MIRROR2'. At the START vertex no
    hop has been appended yet and the breadcrumb is the root's own id, which
    is returned unchanged. The traversal tag is deliberately dropped: which
    traversal launched this leg is already recorded by the PRECEDING INTERSECT
    record's `action:` field, so keeping it here is duplication.
    """
    last_hop = path.split(PATH_SEPARATOR)[-1]
    if last_hop.endswith(")"):
        # A hop is always `tag(id)`: `extend_path` is the only writer of a breadcrumb
        # and a `node_id` cannot contain '(', so the tags' parentheses are unambiguous.
        return last_hop[last_hop.index("(") + 1:last_hop.rindex(")")]
    return last_hop


def read_log_lines(log_file) -> list:
    """Read `log_file` and return its trace rows, in trace order, header excluded.

    For full-sequence assertions: a test pastes the known-good table in verbatim
    and compares line-for-line, so a failure prints the whole trace next to the
    whole expectation, row-aligned. `read_log_table` is these rows as one string.
    """
    with open(log_file, encoding="utf-8") as log:
        return [line.rstrip("\n") for line in log
                if line.strip() and line.rstrip() != HEADER_LINE]


def read_log_table(log_file, types=None) -> str:
    """Render `log_file` as the table: `HEADER_LINE`, then the file's own rows.

    Args:
        log_file: the trace log written by `Scene(log_file=...)`.
        types (list, optional): filter to these TYPE tokens, e.g.
            `read_log_table("luminous.log", types=[TERMINATION])`. A filter drops
            the free-form `MESSAGE` rows; ask for them by name to see them.

    Returns:
        The table as a string; "" when no row matches.
    """
    rows = read_log_lines(log_file)
    if types is not None:
        wanted = set(types)
        rows = [row for row in rows if type_of(row) in wanted]
    if not rows:
        return ""
    return "\n".join([HEADER_LINE] + rows)

# --- trajectory organization (read-side) ------------------------------------
# A trace log is written in the order the ray tree is walked: down a fork, unwind
# it, take the next. A TRAJECTORY is one root-to-leaf path of that tree - what a
# reader means by "a ray path" - and it is recoverable from what the file already
# says: the `path:` breadcrumb of a `LEG` row, and the trace order that nests a
# leg inside the leg that forked it. No column is added, because a byte-for-byte
# asserted log cannot grow one: this is a reading of the table, not a change to it.

END_OUTCOME = "end"                    # a source is in direct view from this leg
INTERIOR_OUTCOME = "interior"          # this leg forks children: a prefix, not a path
UNFINISHED_OUTCOME = "unfinished"      # no source, no termination, no child: a log gap
TRAJECTORY_OUTCOMES = (END_OUTCOME, "ray_escaped", "bounces_exhausted",
                       "transmit_budget_exhausted", INTERIOR_OUTCOME, UNFINISHED_OUTCOME)

PATH_OFFSET = sum(width for _, width in LOG_COLUMNS) + len(LOG_GUTTER) * len(LOG_COLUMNS)


def column_of(row: str, name: str) -> str:
    """Slice one fixed-width column out of a laid-out row, at its declared offset.

    A cell wider than its column (a `node_id` past 16 characters) shifts what
    follows, per the layout rules in `format_row`; the readers here are for the
    bounded ids the examples and tests issue.
    """
    offset = 0
    for column, width in LOG_COLUMNS:
        if column == name:
            return row[offset:offset + width].strip()
        offset += width + len(LOG_GUTTER)
    return ""


def path_of(row: str) -> str:
    """The `path:` field of a laid-out row: the free text after the last column."""
    return row[PATH_OFFSET:].strip()


def _leg(detector: str, breadcrumb: str, depth: int, row: str) -> dict:
    """One leg of the tree, empty of outcome and children, ready to be filled."""
    return {"detector": detector, "breadcrumb": breadcrumb, "depth": depth,
            "outcome": None, "shaders": 0, "children": 0, "rays": column_of(row, "n"),
            "b": column_of(row, "b"), "d": column_of(row, "d"),
            "legs_seen": 0, "subtree": [], "rows": [row]}


def _author(stack: list, current: dict, row: str) -> dict:
    """The open leg a breadcrumb-less row was written by.

    A parent leg writes its own rows - its `INTERSECT` forks, the `SHADERS` call
    it makes, its `TERMINATION` - AFTER its children's whole subtree, so the
    newest open leg is not always the author. The `b:`/`d:` counters of a row are
    the counters of the leg that wrote it, so the newest open leg whose counters
    match is the author; with no match, the newest open leg.
    """
    bounce, transmission_depth = column_of(row, "b"), column_of(row, "d")
    for leg in reversed(stack):
        if leg["b"] == bounce and leg["d"] == transmission_depth:
            return leg
    return current


def _assign_outcome(leg: dict) -> str:
    """What this leg became, from the rows attributed to it, deepest legs first.

    `end` when a `CONTEXT` row says a source is in direct view from this leg - the
    `End` vertex of the state tabulation. Otherwise the action of its last
    `TERMINATION` row, which is the log's own word for how the leg died. Otherwise
    `interior` if it forks children, `unfinished` if nothing explains it.
    """
    for child in leg["subtree"]:
        _assign_outcome(child)

    terminations = [column_of(row, "action") for row in leg["rows"] if type_of(row) == TERMINATION]

    if any(type_of(row) == CONTEXT for row in leg["rows"]):
        leg["outcome"] = END_OUTCOME
    elif terminations:
        leg["outcome"] = terminations[-1]
    elif leg["children"]:
        leg["outcome"] = INTERIOR_OUTCOME
    else:
        leg["outcome"] = UNFINISHED_OUTCOME

    return leg["outcome"]


def _subtree_shaders(leg: dict) -> int:
    """The `SHADERS` rows of this leg's subtree: the terms its light contributes."""
    return leg["shaders"] + sum(_subtree_shaders(child) for child in leg["subtree"])


def _leaves(leg: dict) -> list:
    """The legs of this subtree that fork no further: the trajectories themselves."""
    if not leg["subtree"]:
        return [leg]
    leaves = []
    for child in leg["subtree"]:
        leaves.extend(_leaves(child))
    return leaves




def trajectory_clusters(rows) -> list:
    """Group trace rows by the trajectory each one was written for.

    Args:
        rows (list): laid-out trace rows, in trace order - `read_log_lines` gives
            you exactly that.

    Returns one dict per detector, in trace order:

        detector       the root's `node_id`
        breadcrumb     the root's breadcrumb
        tree_shaders   `SHADERS` rows in the whole tree: the terms summed into pixels
        trajectories   the legs that fork no further, in trace order - the ray paths
        legs           every leg of the tree, in trace order
        rows           every row of this tree, in the order the file wrote them

    Each leg carries `breadcrumb`, `depth`, `outcome`, `shaders` (the models that
    ran AT that leg's vertex), `rays`, `children` and its own `rows`. Nesting comes
    from the breadcrumb and the order: a leg at depth n sits inside the last leg at
    depth n-1, and a sibling closes every leg at its own depth or deeper - which
    works because `NODE_ID_PATTERN` forbids a `node_id` from containing a
    breadcrumb delimiter.

    A leg with children is a trajectory PREFIX, so `trajectories` lists the legs
    with `children == 0`: what a reader wants when they ask which paths this scene
    produced, where each ended, and how many shader terms each gathered. The root
    leg IS the cluster dict, so its `rows` are the tree's.

    A row with no breadcrumb - `INTERSECT`, `CONTEXT`, `SHADERS`, `TERMINATION` -
    is attributed to the leg that WROTE it, found by the `b:`/`d:` counters (see
    `_author`), because a parent writes its own rows after its children's whole
    subtree. So a trajectory's `shaders` counts the models that ran at that path's
    own vertex, and the tint a path earns is written on the wall it left, one leg
    up: the detector line, which counts the whole tree, is the number of terms
    summed into the data set.
    """
    roots: list = []
    stack: list = []
    current = None

    for row in rows:
        record_type = type_of(row)

        if record_type == ORIGIN:
            stack.clear()
            root = _leg(column_of(row, "from"), column_of(row, "from"), 0, row)
            root["tree_rows"] = []
            roots.append(root)
            stack.append(root)
            current = root

        elif record_type == LEG:
            breadcrumb = path_of(row)
            depth = breadcrumb.count(PATH_SEPARATOR)
            del stack[depth:]                     # a sibling closes deeper legs
            parent = stack[-1] if stack else None
            origin = column_of(row, "from")

            if parent is None and roots and not roots[-1]["legs_seen"] and roots[-1]["detector"] == origin:
                current = roots[-1]               # the START leg IS the root `ORIGIN` opened
                current["breadcrumb"] = breadcrumb
                current["b"], current["d"] = column_of(row, "b"), column_of(row, "d")
                current["rows"].append(row)
            else:
                current = _leg(origin if parent is None else parent["detector"],
                               breadcrumb, depth, row)
                if parent is None:
                    roots.append(current)
                else:
                    parent["children"] += 1
                    parent["subtree"].append(current)
            stack.append(current)
            current["legs_seen"] += 1

        elif current is not None:
            author = (_author(stack, current, row)
                      if record_type in (CONTEXT, INTERSECT, SHADERS, TERMINATION) else current)
            author["rows"].append(row)
            if record_type == SHADERS:
                author["shaders"] += 1

        if stack:
            stack[0]["tree_rows"].append(row)

    for root in roots:
        _assign_outcome(root)
        root["legs"] = [root] + [leg for child in root["subtree"] for leg in _legs_of(child)]
        for leg in root["legs"]:
            # the rays this leg walked: `n:` of the first row of the leg that carries it
            leg["rays"] = next((column_of(row, "n") for row in leg["rows"] if column_of(row, "n")), "-")
        root["trajectories"] = _leaves(root)
        root["tree_shaders"] = _subtree_shaders(root)
        # every row of this tree, in the order the file wrote them
        root["rows"] = root.pop("tree_rows")

    return roots


def _legs_of(leg: dict) -> list:
    """This leg and every leg below it, in trace order."""
    legs = [leg]
    for child in leg["subtree"]:
        legs.extend(_legs_of(child))
    return legs


def format_trajectories(clusters) -> str:
    """Render `trajectory_clusters` as one block per detector.

    A header line - the detector, the `SHADERS` rows of its whole tree (the terms
    summed into the data set), and how many trajectories and legs it walked - then
    one line per trajectory: its breadcrumb, how the log says it ended, the rays
    that walked it, and the shader terms that ran at its own vertex. A trajectory
    with `shaders 0` was traced and found no light, or earned its tint on a wall
    behind it; `trajectory_clusters` says which.
    """
    blocks = []

    for root in clusters:
        trajectories = root["trajectories"]
        width = max([len(root["breadcrumb"])] + [len(leg["breadcrumb"]) for leg in trajectories])
        lines = [f"{root['detector']}  {root['tree_shaders']} shader term(s), "
                 f"{len(trajectories)} trajector(ies), {len(root['legs'])} leg(s)"]
        for leg in trajectories:
            lines.append(f"  {leg['breadcrumb'].ljust(width)}  {leg['outcome'].ljust(26)}"
                         f"  rays {leg['rays'] or '-'}  shaders {leg['shaders']}")
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


class _TableFormatMixin:
    """Writes `HEADER_LINE` before the first row, and keeps every line on the grid.

    A line that is not a trace record - `detector.py`'s data-size summary, a
    warning from anywhere - has no columns to sit in, so it is parked in the
    `path` column under `MESSAGE`. The file stays table-shaped on every line
    rather than gaining a ragged free-form region, and `types=` filters it away.
    """

    def emit(self, record) -> None:
        try:
            message = self.format(record)
            if not is_state_line(message):
                message = format_row({"TYPE": MESSAGE, PATH_COLUMN: message})
            if not self._header_written:
                self._header_written = True
                self.stream.write(HEADER_LINE + "\n")
            record.msg, record.args = message, None
            super().emit(record)
        except Exception:
            self.handleError(record)


class TableStreamHandler(_TableFormatMixin, logging.StreamHandler):
    """Streams the trace to the terminal as the table format, one row per record."""

    def __init__(self, stream=None) -> None:
        super().__init__(stream)
        self._header_written = False


class TableFileHandler(_TableFormatMixin, logging.FileHandler):
    """Writes the trace to a file as the table format, one row per record.

    Written as the records are produced, so the file is readable during a run and
    complete after a crash - the layout needs no look-ahead.
    """

    def __init__(self, filename, mode="a", encoding=None, delay=False, errors=None) -> None:
        super().__init__(filename, mode, encoding, delay, errors)
        self._header_written = False


def _cli(argv) -> int:
    """Entry point for `python -m src.utilities.logconfig <log_file> [--types ...]`."""
    import argparse
    import os

    parser = argparse.ArgumentParser(
        prog="logconfig",
        description="Render a luminous trace log as an aligned ASCII table.")
    parser.add_argument("log_file", nargs="?", default="luminous.log",
                        help="the trace log written by Scene(log_file=...)")
    parser.add_argument("--types", nargs="*", default=None,
                        help="filter to these TYPE tokens, e.g. --types %s %s"
                             % (TERMINATION, SHADERS))
    parser.add_argument("--trajectories", action="store_true",
                        help="group the log by trajectory instead of printing the table: "
                             "one block per detector, one line per ray path, with the "
                             "outcome the log reports and the shader terms it gathered")
    args = parser.parse_args(argv)

    if not os.path.exists(args.log_file):
        print("no such log file: %s\npass a path, e.g. `python -m src.utilities.logconfig "
              "results/luminous.log`" % args.log_file, file=sys.stderr)
        return 2

    if args.trajectories:
        clusters = trajectory_clusters(read_log_lines(args.log_file))
        if not clusters:
            print("no trace records in %s (empty log?)" % args.log_file, file=sys.stderr)
            return 1
        print(format_trajectories(clusters))
        return 0

    table = read_log_table(args.log_file, types=args.types)
    if not table:
        print("no trace records in %s (empty log?)" % args.log_file, file=sys.stderr)
        return 1

    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))