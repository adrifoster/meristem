"""Local cross-process regressions for CLI updates to a single run."""

from contextlib import contextmanager, nullcontext
import json
import multiprocessing
from unittest.mock import patch

import pytest

from meristem.run.cli import main
from meristem.run.model_run import ModelRun


class _Scheduler:
    """Return fictional IDs without running or submitting a script."""

    name = "fake"

    def __init__(self, pause, job_id="5001.fake"):
        self.pause = pause
        self.job_id = job_id

    def submit(self, _script):
        """Pause immediately before recording a fictional submission."""
        self.pause()
        return self.job_id


def _call(root, args, paused, release, notify):
    def park():
        notify.send("paused")
        if not release.wait(15):
            raise TimeoutError("test never released the worker")

    scheduler = _Scheduler(park if paused == "submit" else lambda: None)
    with patch("meristem.run.model_run.get_scheduler", return_value=scheduler):
        if paused == "replace":
            replace = patch("meristem.utils.os.replace", side_effect=lambda *_: park())
        else:
            replace = nullcontext()
        with replace:
            notify.send("starting")
            notify.send(main([*args, "--root", str(root), "--debug"]))


@contextmanager
def _worker(root, args, paused=None):
    ctx = multiprocessing.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    release = ctx.Event()
    process = ctx.Process(target=_call, args=(root, args, paused, release, send))
    process.start()
    send.close()
    try:
        assert _receive(receive) == "starting"
        yield process, receive, release
    finally:
        if process.is_alive():
            release.set()
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        receive.close()


def _receive(pipe):
    assert pipe.poll(10), "worker did not respond"
    return pipe.recv()


def _make_run(root, submitted, second_stage=False):
    script = root.with_suffix(".sh")
    script.touch()
    stage_config = {"script": str(script), "queue": "regular"}
    stages = [{"name": "stage", **stage_config}]
    if second_stage:
        stages.insert(0, {"name": "initial", **stage_config})
    run = ModelRun.create(
        {
            "root": str(root),
            "project": "TEST",
            "run_id": "demo",
            "stages": stages,
        },
        scheduler=_Scheduler(lambda: None, "5000.fake"),
    )
    if submitted:
        run.submit()
    return root / "run_state.json"


def _stage(path):
    return json.loads(path.read_text(encoding="utf-8"))["stages"][-1]["state"]


RECORD = [
    "record-cime-jobs",
    "--stage",
    "stage",
    "--job-ids",
    "case.run:7001.fake",
    "--attempt",
    "1",
]


@pytest.mark.parametrize(
    ("args", "job_field"),
    [
        (["submit"], "job_id"),
        (["advance", "--stage", "initial", "--attempt", "1"], "job_id"),
        (
            ["submit-advance", "--stage", "stage", "--cime-job-id", "7001.fake"],
            "advance_job_id",
        ),
    ],
)
def test_callback_keeps_its_ids_when_submission_overlaps(tmp_path, args, job_field):
    """A callback sees the saved attempt and cannot be overwritten by it."""
    state = _make_run(
        tmp_path / "run",
        submitted=args[0] != "submit",
        second_stage=args[0] == "advance",
    )
    with _worker(state.parent, args, paused="submit") as (_, writer, release):
        assert _receive(writer) == "paused"
        with _worker(state.parent, RECORD) as (_, callback, _):
            # If an unguarded callback finishes first, capture its value before
            # releasing the stale writer so the lost update is visible.
            callback_finished = callback.poll(0.5)
            if callback_finished:
                assert _receive(callback) == 0
                print(f"callback before writer's save: {_stage(state)}")
            release.set()
            if not callback_finished:
                assert _receive(callback) == 0
            assert _receive(writer) == 0

    saved = _stage(state)
    assert saved[job_field] == "5001.fake"
    assert saved["attempts"] == 1
    assert saved["cime_job_ids"] == ["7001.fake"]


def test_killed_writer_releases_only_its_run_without_replacing_json(tmp_path):
    """An independent run proceeds, and the killed writer leaves valid JSON."""
    first = _make_run(tmp_path / "first", submitted=True)
    second = _make_run(tmp_path / "second", submitted=True)
    original = first.read_bytes()
    with _worker(first.parent, RECORD, paused="replace") as (process, pipe, _):
        assert _receive(pipe) == "paused"
        with _worker(second.parent, RECORD) as (_, other, _):
            assert _receive(other) == 0
        assert _stage(second)["cime_job_ids"] == ["7001.fake"]
        assert first.read_bytes() == original
        process.kill()
        process.join(timeout=5)
        assert process.exitcode not in (None, 0)

    assert first.read_bytes() == original
    with _worker(first.parent, RECORD) as (_, next_update, _):
        assert _receive(next_update) == 0
    assert _stage(first)["cime_job_ids"] == ["7001.fake"]


def test_whole_cli_clean_allows_reusing_the_root(tmp_path):
    """A completed transaction leaves no lock artifact for clean to remove."""
    state = _make_run(tmp_path / "run", submitted=False)
    with _worker(state.parent, ["clean", "--yes"]) as (_, result, _):
        assert _receive(result) == 0
    assert not state.parent.exists()
    assert _make_run(state.parent, submitted=False).is_file()


def test_clean_refuses_recreated_run_after_confirmation(tmp_path, monkeypatch, capsys):
    """Confirmation must not approve a different run at the same path."""
    root = tmp_path / "run"
    state = _make_run(root, submitted=False)
    sentinel = root / "demo_stage.log"
    sentinel.write_text("original fixture", encoding="utf-8")

    def replace_run(_prompt):
        root.rename(tmp_path / "original")
        _make_run(root, submitted=False)
        sentinel.write_text("replacement fixture", encoding="utf-8")
        return "y"

    monkeypatch.setattr("builtins.input", replace_run)
    monkeypatch.setattr(
        "meristem.run.model_run.get_scheduler", lambda _: _Scheduler(lambda: None)
    )
    assert main(["clean", "--root", str(root)]) == 1
    assert "changed" in capsys.readouterr().err
    assert state.is_file()
    assert sentinel.read_text(encoding="utf-8") == "replacement fixture"


def test_clean_refuses_different_target_after_confirmation(
    tmp_path, monkeypatch, capsys
):
    """RUNDIR changes must be caught with the final destructive plan."""
    root = tmp_path / "run"
    state = _make_run(root, submitted=False)
    case = root / "stage"
    case.mkdir()
    (case / "xmlquery").touch()
    before = tmp_path / "one" / "stage" / "out"
    after = tmp_path / "two" / "stage" / "out"
    for target in (before, after):
        target.mkdir(parents=True)
        (target / "sentinel").write_text("keep", encoding="utf-8")
    current = before

    def confirm_after_change(_prompt):
        nonlocal current
        current = after
        return "y"

    monkeypatch.setattr("meristem.run.model_run.run_command", lambda *_: str(current))
    monkeypatch.setattr("builtins.input", confirm_after_change)
    monkeypatch.setattr(
        "meristem.run.model_run.get_scheduler", lambda _: _Scheduler(lambda: None)
    )
    assert main(["clean", "--root", str(root)]) == 1
    assert "targets changed" in capsys.readouterr().err
    assert state.is_file()
    assert (before / "sentinel").is_file()
    assert (after / "sentinel").is_file()


def _attempt_nested_update(root, other, notify):
    with patch(
        "meristem.run.model_run.get_scheduler",
        return_value=_Scheduler(lambda: None),
    ):
        try:
            with ModelRun.update(root):
                with ModelRun.update(other):
                    notify.send("independent")
                with ModelRun.update(root / ".." / root.name):
                    notify.send("unexpected nesting")
        except RuntimeError as exc:
            notify.send(str(exc))
        with ModelRun.update(root):
            notify.send("reacquired")


def test_same_thread_reentry_fails_promptly_and_allows_reacquisition(tmp_path):
    """Exercise the actual OS lock in a process with bounded cleanup."""
    first = _make_run(tmp_path / "one", submitted=False)
    second = _make_run(tmp_path / "two", submitted=False)
    ctx = multiprocessing.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=_attempt_nested_update, args=(first.parent, second.parent, send)
    )
    process.start()
    send.close()
    try:
        assert _receive(receive) == "independent"
        assert "already updating" in _receive(receive)
        assert _receive(receive) == "reacquired"
    finally:
        process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        receive.close()
