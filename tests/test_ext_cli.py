import os
import subprocess
import sys

import pytest

from tests import support_extension as sx

REPO = sx.REPO_ROOT


def test_help_runs_without_importing_the_package():
    shown = subprocess.run(
        [sys.executable, "-X", "importtime", str(sx.ENTRY), "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        check=False,
    )
    assert shown.returncode == 0
    assert "--out-dir" in shown.stdout
    assert "rivwq" not in shown.stderr


def test_help_names_the_modes_the_machines_the_tag_and_the_failure_rules():
    text = " ".join(sx.cli("--help").stdout.split())
    for words in (
        "--check-only",
        "--run-real",
        "--machine",
        "--resume",
        "--e4-sha256",
        "frozen-extension-v1",
        "not on this machine",
        "e3_oot and e4_oot only on the pc",
        "counts, file names and hashes only",
    ):
        assert words in text, words


def test_plan_prints_the_config_and_reads_no_data():
    shown = sx.cli("--plan")
    assert shown.returncode == 0, shown.stderr
    assert "e1: 13 folds and 7 year folds" in shown.stdout
    assert "e2: 48 units, 240 fits" in shown.stdout
    assert "e4: 96 units, 1064 inner folds, 5320 fits" in shown.stdout
    assert shown.stdout.rstrip().endswith("plan only: no data read")


@pytest.mark.parametrize("package", ["e1", "e2"])
def test_plan_of_e1_and_e2_needs_run_real_for_real_data(package):
    shown = sx.cli("--plan", "--package", package)
    assert shown.returncode == 2
    assert "--run-real" in shown.stderr


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--run",), "--run needs --package"),
        (("--run", "--package", "e5", "--resume"), "--resume needs --run and --package e2 or e4"),
        (("--plan", "--package", "e2", "--resume"), "--resume needs --run"),
        (("--run", "--package", "e4", "--e4-sha256", "a"), "--e4-sha256 is used only"),
        (("--check-only", "--package", "e1"), "--check-only checks every package"),
        (("--run", "--package", "e6"), "invalid choice"),
        (("--run", "--package", "e5", "--machine", "desktop"), "invalid choice"),
    ],
)
def test_argument_rules(arguments, message):
    shown = sx.cli(*arguments)
    assert shown.returncode == 2
    assert message in shown.stderr


@pytest.mark.parametrize(
    "arguments",
    [("--check-only",), ("--run", "--package", "e5", "--machine", "laptop")],
)
def test_real_data_without_run_real_is_refused(arguments):
    shown = sx.cli(*arguments)
    assert shown.returncode == 2
    assert "refused" in shown.stderr and "--run-real" in shown.stderr


def make_dry_run(*args: str) -> str:
    shown = subprocess.run(
        ["make", "--no-print-directory", "-n", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return shown.stdout.strip()


def test_the_make_target_passes_the_options_through():
    line = make_dry_run(
        "extension",
        "MODE=run",
        "PACKAGE=e4_oot",
        "MACHINE=pc",
        "E4_SHA256=abc",
        "RUN_REAL=1",
        "WORKERS=2",
    )
    expected = "pipeline/extension.py --run --package e4_oot --machine pc   --workers 2"
    assert line.endswith(f"{expected} --e4-sha256 abc --run-real")
    line = make_dry_run("extension", "CHECK_ONLY=1", "RUN_REAL=1")
    assert "pipeline/extension.py --check-only" in line and line.endswith("--run-real")
    line = make_dry_run(
        "extension", "MODE=run", "PACKAGE=e2", "MACHINE=laptop", "RESUME=1", "RUN_REAL=1"
    )
    assert "--package e2 --machine laptop  --resume" in line
