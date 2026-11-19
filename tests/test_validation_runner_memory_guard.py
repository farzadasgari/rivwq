import json
import os
import signal

import pytest

from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_memory as rmem
from tests import support_runner as support

LOW = int(0.5 * rmem.BYTES_PER_GIB)
HIGH = int(8 * rmem.BYTES_PER_GIB)


class FakeReader:
    def __init__(self, low_reads, progress_path=None, signal_after=None):
        self.low_reads = low_reads
        self.progress_path = progress_path
        self.signal_after = signal_after
        self.calls = 0
        self.seen_while_waiting = []

    def __call__(self):
        self.calls += 1
        if self.signal_after is not None and self.calls == self.signal_after:
            os.kill(os.getpid(), signal.SIGTERM)
        if self.calls <= self.low_reads:
            if self.progress_path is not None and self.progress_path.exists():
                self.seen_while_waiting.append(json.loads(self.progress_path.read_text()))
            return LOW
        return HIGH


def guard(reader):
    return rmem.memory_guard(support.settings(), reader)


def run(units, run_dir, reader, workers=2):
    caps = {name: workers for name in ("random_forest", "hist_gradient_boosting")}
    return engine.run_units(
        units,
        support.dummy_job(),
        run_dir,
        support.settings(),
        caps,
        support.plan().seeds,
        support.run_state(run_dir.name),
        None,
        False,
        None,
        guard(reader),
    )


def progress(run_dir):
    return json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))


def test_threshold_default_is_one_and_a_half_gib_from_the_config():
    assert support.settings()["memory_guard"]["min_available_gib"] == 1.5
    assert guard(lambda: HIGH).min_available_bytes == int(1.5 * rmem.BYTES_PER_GIB)


def test_reads_mem_available_from_meminfo(tmp_path):
    path = tmp_path / "meminfo"
    path.write_text("MemTotal:  16000000 kB\nMemAvailable:    2048 kB\n", encoding="utf-8")
    assert rmem.read_mem_available(path) == 2048 * 1024
    path.write_text("MemTotal:  16000000 kB\n", encoding="utf-8")
    with pytest.raises(rmem.MemoryReadError):
        rmem.read_mem_available(path)


def test_the_real_reader_returns_a_positive_value():
    assert rmem.read_mem_available() > 0


def test_low_memory_waits_then_every_unit_runs(tmp_path):
    units = support.small_units()
    reader = FakeReader(low_reads=20, progress_path=tmp_path / "run" / "progress.json")
    outcome = run(units, tmp_path / "run", reader)
    assert outcome.status == engine.FINISHED
    assert sorted(outcome.completed) == sorted(unit.unit_id for unit in units)
    record = progress(tmp_path / "run")["memory_guard"]
    assert record["waits"] == 1
    assert record["waiting"] is False
    assert record["wait_seconds_total"] > 0
    assert record["min_available_gib"] == 1.5
    assert outcome.memory_guard["waits"] == 1


def test_no_unit_starts_while_memory_is_low_and_progress_shows_the_wait(tmp_path):
    units = support.small_units()
    reader = FakeReader(low_reads=10, progress_path=tmp_path / "run" / "progress.json")
    run(units, tmp_path / "run", reader)
    waiting = [
        payload for payload in reader.seen_while_waiting if payload["memory_guard"]["waiting"]
    ]
    assert waiting
    for payload in waiting:
        assert payload["current_units"] == []
        assert payload["units_done"] == 0
        assert payload["memory_guard"]["available_gib"] == rmem.gib(LOW)
        assert payload["memory_guard"]["waiting_since"] is not None


def test_a_wait_after_some_units_resumes_when_memory_returns(tmp_path):
    units = support.small_units()
    calls = {"n": 0}

    def reader():
        calls["n"] += 1
        return LOW if 3 <= calls["n"] <= 12 else HIGH

    outcome = run(units, tmp_path / "run", reader, workers=1)
    assert outcome.status == engine.FINISHED
    assert len(outcome.completed) == len(units)
    assert outcome.memory_guard["waits"] == 1


def test_a_stop_signal_while_waiting_for_memory_stops_cleanly(tmp_path):
    units = support.small_units()
    reader = FakeReader(low_reads=10**6, signal_after=5)
    outcome = run(units, tmp_path / "run", reader)
    assert outcome.status == engine.STOPPED
    assert outcome.completed == []
    assert progress(tmp_path / "run")["memory_guard"]["waiting"] is True


def test_runs_without_a_guard_have_no_memory_field(tmp_path):
    support.run(support.small_units(), tmp_path / "run")
    assert "memory_guard" not in progress(tmp_path / "run")


def test_execute_run_records_the_guard_in_the_manifest(tmp_path):
    result = engine.execute_run(
        support.REPO_ROOT,
        support.plan(),
        support.small_units(),
        support.dummy_job(),
        tmp_path / "out",
        "memory",
        False,
        {"random_forest": 2, "hist_gradient_boosting": 2},
        support.settings(),
        {},
        show_progress=False,
        memory_reader=FakeReader(low_reads=3),
    )
    session = result["manifest"]["sessions"][-1]
    assert session["memory_guard"]["waits"] == 1
    assert session["memory_guard"]["min_available_gib"] == 1.5
