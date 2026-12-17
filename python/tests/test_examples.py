"""The examples run and their checks hold (each one asserts its results against an enumeration)."""

import os
import runpy

import pytest

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def example(name):
    return runpy.run_path(os.path.join(EXAMPLES, f"{name}.py"))


def test_bayesian_network(capsys):
    example("bayesian_network")["main"]()
    assert "P(D = d0 | B = b1) = 0.550000" in capsys.readouterr().out


def test_probabilistic_graph(capsys):
    example("probabilistic_graph")["main"]()
    assert "P(A reaches E) = 0.620960" in capsys.readouterr().out


def test_solve(capsys):
    path = os.path.join(EXAMPLES, "..", "..", "tests", "instances", "bayesian_networks", "asia_xray_true.cnf")
    example("solve")["main"]([path])
    assert "most probable model" in capsys.readouterr().out


def test_digit_addition(capsys):
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    example("digit_addition")["main"](["--epochs", "1"])
    assert "epoch 1" in capsys.readouterr().out
