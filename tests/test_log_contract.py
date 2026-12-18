"""Every reverse-trace test must assert against the trace log.

A test that builds `expected_log` and never hands it to `assert_log_matches`
verifies nothing: the scene traces, the pixel check runs, and the log - the
actual contract of these tests - is discarded. That is easy to do by accident
when a test is assembled in pieces, and it passes green.

This meta-test reads the trace-test modules with `ast` and fails, naming each
function, if any `test_*` function lacks the call.
"""

import ast
import pathlib

TEST_MODULES = (
    "test_reverse_trace.py",
    "test_reverse_trace_refraction.py",
    "test_reverse_trace_mixed.py",
    "test_reverse_trace_forks.py",
)

CALL = "assert_log_matches"


def _call_names(node: ast.AST) -> set:
    """The names of every plain (unqualified) function called inside `node`."""
    return {call.func.id for call in ast.walk(node)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)}


def test_every_trace_test_asserts_its_log():
    """Each trace test must compare the trace log against its known sequence."""
    here = pathlib.Path(__file__).parent
    missing = []

    for name in TEST_MODULES:
        tree = ast.parse((here / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                if CALL not in _call_names(node):
                    missing.append(f"{name}::{node.name}")

    assert not missing, (
        "these tests never assert the trace log, so they certify nothing: "
        f"{', '.join(missing)}"
    )
