"""
pytest tests/test_log_trajectories.py -v

The trace log is written in the order the ray tree is walked, so a TRAJECTORY -
one root-to-leaf path, the thing a reader means by "a ray path" - is a reading of
the table, not a row in it. `trajectory_clusters` performs that reading from the
`path:` breadcrumb and the trace order alone, which is how it can group a log
without a new column: a log asserted byte for byte cannot grow one.

These tests pin the reader with rows built by `state_line`, the same writer the
tracer uses, so no scene is traced. The fixtures are the real shapes: a
transmission chain that ends at a source, the dead subsurface leg forked off the
same wall, and a front-surface leg that escapes.

What the reader promises, and what these tests hold it to:

- A leg nests inside the leg that forked it, by breadcrumb depth and order.
- A breadcrumb-less row belongs to the leg that WROTE it. A parent writes its own
  rows after its children's whole subtree, so the newest open leg is not the
  author; the `b:`/`d:` counters are the author's, and the tests below put a
  parent's `TERMINATION` after its child's escape to prove the counters are used.
- `end` when a `CONTEXT` row shows a source in direct view from the leg;
  otherwise the action of the leg's last `TERMINATION`; otherwise `interior` for a
  leg that forks, `unfinished` for a leg nothing explains.
- A trajectory is a leg with no children, so a prefix leg is never listed as one.
- Every `SHADERS` row is counted once: the detector's total is the number of terms
  summed into the data set, and a path that gathered none reads `shaders 0`.
- A volume crossed straight is tinted TWICE, one row per wall (the state
  tabulation's pair of `Transmit` transitions), so the fixture's tree total is 2 -
  one row owned by the `START` leg, one by the `T_IN` leg.
"""

from src.utilities.logconfig import (
    CONTEXT,
    INFINITY_TARGET,
    INTERSECT,
    LEG,
    MESSAGE,
    ORIGIN,
    R_EXT,
    R_INT,
    SHADERS,
    TERMINATION,
    T_IN,
    T_OUT,
    END_OUTCOME,
    HEADER_LINE,
    INTERIOR_OUTCOME,
    format_row,
    format_trajectories,
    state_line,
    trajectory_clusters,
)


def one_refraction_rows() -> list:
    """The one-refraction trace, row for row, with no scene traced.

    CAM_1 enters GLASS_1, leaves it, and the lamp is in direct view of that exit
    vertex; the inner wall forks a subsurface leg that escapes, and the
    front-surface leg off the glass escapes too.

    Two `SHADERS` rows tint the light the chain brings home, one per wall the ray
    crosses: the far wall's is written by the `T_IN` leg (b=0, d=1), the wall the
    ray leaves, and the near wall's by the `START` leg (b=0, d=0), the wall the
    ray entered. Neither is written by the leg that saw the lamp - that leg ends
    at the `End` vertex, and a chain's tint is earned on the walls it crossed.
    """
    return [
        state_line(ORIGIN, "CAM_1", "CAM_1", "init_trace", n=1),
        state_line(LEG, "CAM_1", "START", "reverse_leg", hop=1, b=0, d=0, path="CAM_1"),
        state_line(INTERSECT, "CAM_1", "GLASS_1", T_IN, hop=1, b=0, d=0, n=1),
        state_line(LEG, "GLASS_1", "TRANS-IN", "reverse_leg", hop=2, b=0, d=1,
                   path="CAM_1->T_IN(GLASS_1)"),
        state_line(INTERSECT, "GLASS_1", "GLASS_1", T_OUT, hop=2, b=0, d=1, n=1),
        state_line(LEG, "GLASS_1", "TRANS-OUT", "reverse_leg", hop=3, b=0, d=2,
                   path="CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)"),
        state_line(CONTEXT, "GLASS_1", "LAMP_1", "query_visibility", hop=3, b=0, d=2, n=1),
        state_line(TERMINATION, "GLASS_1", INFINITY_TARGET, "ray_escaped", hop=3, b=0, d=2, n=1),
        state_line(SHADERS, "GLASS_1", "GLASS_1", "transmission_model", hop=3, b=0, d=1, n=1, src=1),
        state_line(INTERSECT, "GLASS_1", "GLASS_1", R_INT, hop=3, b=0, d=1, n=1),
        state_line(LEG, "GLASS_1", "SUBSURF-REFLECT", "reverse_leg", hop=4, b=1, d=1,
                   path="CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)"),
        state_line(INTERSECT, "GLASS_1", "GLASS_1", T_OUT, hop=4, b=1, d=1, n=1),
        state_line(LEG, "GLASS_1", "TRANS-OUT", "reverse_leg", hop=5, b=1, d=2,
                   path="CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)->T_OUT(GLASS_1)"),
        state_line(TERMINATION, "GLASS_1", INFINITY_TARGET, "ray_escaped", hop=5, b=1, d=2, n=1),
        state_line(TERMINATION, "GLASS_1", "GLASS_1", "bounces_exhausted", hop=5, b=1, d=1, n=1),
        state_line(SHADERS, "CAM_1", "GLASS_1", "transmission_model", hop=5, b=0, d=0, n=1, src=1),
        state_line(INTERSECT, "CAM_1", "GLASS_1", R_EXT, hop=5, b=0, d=0, n=1),
        state_line(LEG, "GLASS_1", "SURF-REFLECT", "reverse_leg", hop=6, b=1, d=0,
                   path="CAM_1->R_EXT(GLASS_1)"),
        state_line(TERMINATION, "GLASS_1", INFINITY_TARGET, "ray_escaped", hop=6, b=1, d=0, n=1),
    ]
def two_detector_rows() -> list:
    """Two roots in one file: a sensor that sees the lamp, and one that escapes."""
    return [
        state_line(ORIGIN, "CAM_1", "CAM_1", "init_trace", n=1),
        state_line(LEG, "CAM_1", "START", "reverse_leg", hop=1, b=0, d=0, path="CAM_1"),
        state_line(CONTEXT, "CAM_1", "LAMP_1", "query_visibility", hop=1, b=0, d=0, n=1),
        state_line(SHADERS, "CAM_1", "CAM_1", "emission_model", hop=1, b=0, d=0, src=1),
        state_line(ORIGIN, "CAM_2", "CAM_2", "init_trace", n=1),
        state_line(LEG, "CAM_2", "START", "reverse_leg", hop=2, b=0, d=0, path="CAM_2"),
        state_line(TERMINATION, "CAM_2", INFINITY_TARGET, "ray_escaped", hop=2, b=0, d=0, n=1),
    ]


class TestClustering:

    def test_a_tree_is_one_cluster_per_detector(self):
        clusters = trajectory_clusters(one_refraction_rows())

        assert len(clusters) == 1
        root = clusters[0]
        assert root["detector"] == "CAM_1"
        assert len(root["legs"]) == 6
        assert root["rows"] == one_refraction_rows()  # every row of the tree, in trace order

    def test_legs_nest_by_breadcrumb_depth_and_order(self):
        root = trajectory_clusters(one_refraction_rows())[0]

        assert [(leg["breadcrumb"], leg["depth"], leg["children"]) for leg in root["legs"]] == [
            ("CAM_1", 0, 2),
            ("CAM_1->T_IN(GLASS_1)", 1, 2),
            ("CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)", 2, 0),
            ("CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)", 2, 1),
            ("CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)->T_OUT(GLASS_1)", 3, 0),
            ("CAM_1->R_EXT(GLASS_1)", 1, 0),
        ]

    def test_a_leg_with_children_is_not_a_trajectory(self):
        root = trajectory_clusters(one_refraction_rows())[0]

        assert [leg["breadcrumb"] for leg in root["trajectories"]] == [
            "CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)",
            "CAM_1->T_IN(GLASS_1)->R_INT(GLASS_1)->T_OUT(GLASS_1)",
            "CAM_1->R_EXT(GLASS_1)",
        ]

    def test_two_detectors_are_two_clusters(self):
        clusters = trajectory_clusters(two_detector_rows())

        assert [cluster["detector"] for cluster in clusters] == ["CAM_1", "CAM_2"]
        assert clusters[0]["trajectories"][0]["outcome"] == END_OUTCOME
        assert clusters[0]["tree_shaders"] == 1
        assert clusters[1]["trajectories"][0]["outcome"] == "ray_escaped"
        assert clusters[1]["tree_shaders"] == 0


class TestOutcomes:

    def test_a_leg_that_sees_a_source_is_end(self):
        root = trajectory_clusters(one_refraction_rows())[0]
        seeing_the_lamp, = [leg for leg in root["legs"]
                            if leg["breadcrumb"].endswith("T_IN(GLASS_1)->T_OUT(GLASS_1)")]

        assert seeing_the_lamp["outcome"] == END_OUTCOME

    def test_the_termination_that_closed_a_parent_leg_is_its_own_outcome(self):
        """The subsurface leg's `bounces_exhausted` is written after its child escapes.

        The child's `ray_escaped` row (b=1, d=2) comes first, then the parent's
        (b=1, d=1). Attribution by the newest open leg would blame the child, so
        its trajectory would read `bounces_exhausted` - a budget the transmission
        chain never spent - and the parent would read `unfinished`.
        """
        root = trajectory_clusters(one_refraction_rows())[0]
        subsurface, = [leg for leg in root["legs"] if leg["breadcrumb"].endswith("R_INT(GLASS_1)")]
        escaped, = [leg for leg in root["legs"]
                    if leg["breadcrumb"].endswith("R_INT(GLASS_1)->T_OUT(GLASS_1)")]

        assert subsurface["outcome"] == "bounces_exhausted"
        assert escaped["outcome"] == "ray_escaped"

    def test_a_leg_that_forks_is_a_prefix_not_an_outcome(self):
        root = trajectory_clusters(one_refraction_rows())[0]
        inside_the_glass, = [leg for leg in root["legs"]
                             if leg["breadcrumb"] == "CAM_1->T_IN(GLASS_1)"]

        assert inside_the_glass["outcome"] == INTERIOR_OUTCOME

    def test_a_leg_with_nothing_to_explain_it_is_unfinished(self):
        rows = [
            state_line(ORIGIN, "CAM_1", "CAM_1", "init_trace", n=1),
            state_line(LEG, "CAM_1", "START", "reverse_leg", hop=1, b=0, d=0, path="CAM_1"),
        ]

        root, = trajectory_clusters(rows)
        assert root["trajectories"][0]["outcome"] == "unfinished"

class TestShaderCounts:

    def test_every_shader_row_is_counted_once(self):
        root = trajectory_clusters(one_refraction_rows())[0]

        assert root["tree_shaders"] == 2
        assert sum(leg["shaders"] for leg in root["legs"]) == 2

    def test_a_shader_row_belongs_to_the_leg_that_ran_the_model(self):
        """A volume's two tints are written by the two legs that cross its walls.

        The far wall's `transmission_model` row carries that wall's counters
        (b=0, d=1), not the exit leg's (b=0, d=2), and the near wall's carries the
        `START` leg's (b=0, d=0) - so each lands on the leg that called it, and
        neither on the leg that saw the lamp. That trajectory reads `shaders 0`
        beside a tree total of 2: the light it carried was tinted on the two walls
        behind it.
        """
        root = trajectory_clusters(one_refraction_rows())[0]
        at_the_sensor, = [leg for leg in root["legs"] if leg["breadcrumb"] == "CAM_1"]
        inside_the_glass, = [leg for leg in root["legs"]
                             if leg["breadcrumb"] == "CAM_1->T_IN(GLASS_1)"]
        ends_at_the_lamp, = [leg for leg in root["trajectories"]
                             if leg["outcome"] == END_OUTCOME]

        assert at_the_sensor["shaders"] == 1
        assert inside_the_glass["shaders"] == 1
        assert ends_at_the_lamp["shaders"] == 0

    def test_a_dead_leg_gathers_nothing(self):
        root = trajectory_clusters(one_refraction_rows())[0]
        dead = [leg for leg in root["trajectories"] if leg["outcome"] != END_OUTCOME]

        assert [leg["shaders"] for leg in dead] == [0, 0]


class TestRendering:

    def test_one_line_per_trajectory_with_outcome_and_terms(self):
        lines = format_trajectories(trajectory_clusters(one_refraction_rows())).splitlines()

        assert lines[0].startswith("CAM_1")
        assert "2 shader term(s)" in lines[0]
        assert len(lines) == 4                      # the header, plus the three paths
        assert lines[1].strip().startswith("CAM_1->T_IN(GLASS_1)->T_OUT(GLASS_1)")
        assert "end" in lines[1]
        assert "ray_escaped" in lines[2] and "ray_escaped" in lines[3]

    def test_free_form_rows_do_not_break_the_grouping(self):
        """A `MESSAGE` row - a data-size note, a warning - belongs to no leg."""
        rows = one_refraction_rows() + [format_row({"TYPE": MESSAGE, "path": "1x1 data written"})]

        assert [leg["breadcrumb"] for leg in trajectory_clusters(rows)[0]["trajectories"]] == \
            [leg["breadcrumb"] for leg in trajectory_clusters(one_refraction_rows())[0]["trajectories"]]

    def test_the_header_row_is_not_a_record(self):
        """`read_log_lines` is the reader's input: rows in trace order, header out."""
        rows = one_refraction_rows()

        assert HEADER_LINE not in rows
        assert trajectory_clusters(rows)[0]["detector"] == "CAM_1"

