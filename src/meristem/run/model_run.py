"""ModelRun class - manages full lifecycle of a multi-stage run"""

from __future__ import annotations

import os
import time
import json
from pathlib import Path
import re
import shlex
import shutil
from collections import Counter
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from jinja2 import Environment, FileSystemLoader
import yaml

from meristem.commands import meristem_cmd
from meristem.utils import (
    check_email,
    check_id,
    check_root_new,
    remove_root_if_empty,
    to_absolute_path,
    write_atomically,
    run_command,
)
from .scheduler import DEFAULT_SCHEDULER, JobState, Scheduler, get_scheduler
from .stages import Stage, StageConfig, StageStatus
from .state_lock import lock_run

# templates dir
_TEMPLATES = Path(__file__).parent / "templates"

_ENV = Environment(
    loader=FileSystemLoader(_TEMPLATES),
    keep_trailing_newline=True,
    trim_blocks=True,
    lstrip_blocks=True,
)


def _shquote(value) -> str:
    """Quote a value for safe use as a single shell word in job scripts

    Raises:
        ValueError: if value is None, rather than silently rendering 'None'
    """
    if value is None:
        raise ValueError("cannot shell-quote None in a job script template")
    return shlex.quote(str(value))


_ENV.filters["shquote"] = _shquote

# state file name
_STATE_FILE = "run_state.json"

# characters that are safe in a run_id (used as a directory component).
# longest job name (#PBS -N) PBS Pro accepts
_MAX_JOB_NAME_LENGTH = 236

# the job ID in each "job:ID" entry of a case's JOB_IDS
_CIME_JOB_ID_RE = re.compile(r"[^\s,:]+:([^\s,]+)")

# each job case.submit queues, as CIME logs it: "Submitted job id is 123.desched1"
_SUBMITTED_JOB_ID_RE = re.compile(r"Submitted job id is (\S+)")

# keys that must be present in a config dict.
_REQUIRED_CONFIG_KEYS = frozenset({"root", "stages"})

# seconds after submission that an UNKNOWN setup job still counts as active.
# NCAR's qstat wrapper (qstat-cache) serves a snapshot that lags by minutes, so
# a just-submitted job isn't in it yet
_UNKNOWN_GRACE_SECONDS = 600


type FileIdentity = tuple[int, int, int]


def _file_identity(path: Path) -> FileIdentity:
    """Identify the directory or directory entry, including a link itself."""
    info = path.lstat()
    # Windows provides creation time; use inode change time elsewhere to
    # conservatively invalidate plans if directory entries have changed.
    stamp = getattr(info, "st_birthtime_ns", info.st_ctime_ns)
    return info.st_dev, info.st_ino, stamp


@dataclass(frozen=True)
class CleanPlan:
    """Run identity and the exact paths authorised at confirmation."""

    root: FileIdentity
    state: FileIdentity
    targets: dict[Path, FileIdentity]


def _existing_state_path(root: Path) -> Path:
    """Return the state path for an initialised run."""
    path = root / _STATE_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"No state file found at {path}. "
            "Has this run been initialised with ModelRun.create()?"
        )
    return path


class ModelRun:  # pylint: disable=too-many-instance-attributes
    """
    Manages the full lifecycle of a multi-stage CESM run.

    Use ModelRun.create() to initialise a new run on disk, or
    ModelRun.load() to resume an existing one.

    Attributes
    ===========
    root: working directory; all CIME cases live under here
    run_id: short identifier, e.g. "member_0042" or "my_spinup"
    stages: ordered tuple of Stage instances
    email: email for the machine - can be None
    project: project code to use for job submission. can use os.environ variable
    helper_queue: queue for the small advance and fail jobs (e.g. "develop"),
        or None to use each stage's queue
    scheduler: job scheduler used to submit job scripts. defaults to PBS
    """

    def __init__(
        self,
        root: Path | str,
        run_id: str,
        stages: tuple[Stage, ...] | list[Stage],
        project: str,
        email: str | None = None,
        scheduler: Scheduler | None = None,
        helper_queue: str | None = None,
    ):
        # absolute: the root is written into job scripts, which PBS doesn't run
        # from the current directory (e.g. --root . on the command line)
        self.root = Path(root).resolve()
        self.run_id = run_id
        self.stages: tuple[Stage, ...] = tuple(stages)
        self.email = email
        self.project = project if project else os.getenv("PROJECT", "")
        self._project_from_env = not project
        self.scheduler = scheduler or get_scheduler(DEFAULT_SCHEDULER)
        self.helper_queue = helper_queue or None
        self._validate()

    def _validate(self):
        check_id("run_id", self.run_id)
        if not self.project:
            raise ValueError(
                "project must not be empty and $PROJECT environment variable not set."
            )
        # project and email go into #PBS lines of every job script, so nothing
        # in them may break out of the line
        check_id(
            "project",
            self.project,
            where=" (from $PROJECT)" if self._project_from_env else "",
        )
        if self.email is not None:
            check_email("email", self.email)
        if self.helper_queue is not None:
            check_id("helper_queue", self.helper_queue)
        if not self.stages:
            raise ValueError("stages must not be empty")
        # stages are looked up by name, and share job scripts and case roots by it
        counts = Counter(stage.config.name for stage in self.stages)
        repeated = sorted(name for name, count in counts.items() if count > 1)
        if repeated:
            raise ValueError(f"stage names must be unique, got duplicates {repeated}.")
        # each stage's longest job name is its advance job's (see
        # _write_advance_script); check it now rather than at qsub
        too_long = [
            f"{self.run_id}_{stage.config.name}_advance"
            for stage in self.stages
            if len(f"{self.run_id}_{stage.config.name}_advance") > _MAX_JOB_NAME_LENGTH
        ]
        if too_long:
            raise ValueError(
                f"run_id {self.run_id!r} and its stage names make job names longer "
                f"than PBS allows ({_MAX_JOB_NAME_LENGTH} characters), e.g. "
                f"{too_long[0]!r} ({len(too_long[0])}); shorten the run ID or stage "
                "names."
            )
        # the PBS log file (#PBS -o) lives under root, and PBS directives can't
        # reliably hold paths with whitespace
        if any(char.isspace() for char in str(self.root)):
            raise ValueError(
                f"root {str(self.root)!r} must not contain whitespace "
                "(PBS can't write job logs to such paths)."
            )

    def _validate_stages(self, start: str | None = None):
        """Validate stage configs (there's a script or command, the script exists)

        Not part of _validate so that load still works (e.g. for status) if a
        script has since moved; called at create, submit, and retry instead, so
        a bad later stage fails up front rather than inside an advance job.

        Args:
            start (str | None, optional): validate only this stage and those
            after it (the ones still to run). Defaults to None (all stages).
        """
        idx = self.stage_names.index(start) if start else 0
        for stage in self.stages[idx:]:
            stage.config.validate()

    @classmethod
    def create(
        cls,
        config: Path | str | dict,
        scheduler: Scheduler | None = None,
    ) -> ModelRun:
        """Initialise a brand-new run from a YAML file or config dict.

        Creates root on disk and writes the initial state file.
        Call this once; use load for all subsequent access.

        Args:
            config: path to a YAML file, or a dict with the same schema
            scheduler: scheduler to use. If None, built from the config's
                "scheduler" key (default "pbs")

        Returns:
            ModelRun: ModelRun instance
        Raises:
            ValueError: if required config keys are missing or invalid, or
            root is relative
            FileExistsError: if a state file already exists at the target root,
            indicating that the run has already been initialized
            FileExistsError: if root already exists (even empty), since a whole
            clean deletes root
        """
        cfg = _load_config(config)
        _validate_config(cfg)

        # like the other config paths, a relative root is rejected rather than
        # resolved: it may be an unset environment variable (e.g. $SCRATCH/run)
        root = to_absolute_path("root", cfg["root"])
        state_path = root / _STATE_FILE
        if state_path.exists():
            raise FileExistsError(
                f"A state file already exists at {state_path}. "
                "Use ModelRun.load() to resume an existing run."
            )
        # a whole clean deletes root, so root must be one meristem makes
        check_root_new(root)

        stages = [Stage(config=StageConfig.from_dict(stage)) for stage in cfg["stages"]]
        run = cls(
            root=root,
            run_id=cfg.get("run_id", "run"),
            stages=stages,
            email=cfg.get("email"),
            helper_queue=cfg.get("helper_queue"),
            project=cfg.get("project", ""),
            scheduler=scheduler
            or get_scheduler(cfg.get("scheduler", DEFAULT_SCHEDULER)),
        )
        run._validate_stages()
        run.root.mkdir(parents=True)
        run.save()
        return run

    @classmethod
    def load(cls, root: Path | str, scheduler: Scheduler | None = None) -> ModelRun:
        """Load an existing run from its state file.

        Args:
            root (Path | str): Path to root
            scheduler (Scheduler | None, optional): scheduler to use. If None, built
                from the state file's "scheduler" key (default "pbs")

        Returns:
            ModelRun: ModelRun instance
        Raises:
            FileNotFoundError: if no state file exists at root
        """
        root = Path(root)
        state_path = _existing_state_path(root)

        state = json.loads(state_path.read_text(encoding="utf-8"))

        return cls(
            root=root,
            run_id=state["run_id"],
            email=state.get("email"),
            # None in state files written before helper_queue existed
            helper_queue=state.get("helper_queue"),
            stages=[Stage.from_dict(stage) for stage in state["stages"]],
            project=state.get("project", ""),
            # state files written before the scheduler key existed are PBS runs
            scheduler=scheduler
            or get_scheduler(state.get("scheduler", DEFAULT_SCHEDULER)),
        )

    @classmethod
    @contextmanager
    def update(cls, root: Path | str) -> Iterator[ModelRun]:
        """Load fresh state under the run lock and hold it while it is changed.

        The caller uses normal ModelRun methods to write the state. The lock
        is released when the context exits, including on error or process exit.
        """
        root = Path(root).resolve()
        _existing_state_path(root)
        with lock_run(root):
            yield cls.load(root)

    def save(self):
        """Atomically write current state to ``<root>/run_state.json``.

        Written via a uniquely named temporary file and a rename
        (write_atomically), so the state file is never left partially written,
        even if the process is killed or another process saves at the same time.
        """
        state = {
            "run_id": self.run_id,
            "email": self.email,
            "helper_queue": self.helper_queue,
            "project": self.project,
            "scheduler": self.scheduler.name,
            "stages": [stage.to_dict() for stage in self.stages],
        }
        write_atomically(self.root / _STATE_FILE, json.dumps(state, indent=2))

    @property
    def stage_names(self) -> list[str]:
        """Get list of stage names"""
        return [stage.config.name for stage in self.stages]

    @property
    def current_stage(self) -> Stage | None:
        """Get the first non-DONE stage

        Returns:
            Stage | None: Stage, or None if all complete
        """
        for stage in self.stages:
            if stage.state.status != StageStatus.DONE:
                return stage
        return None

    def unfinished_before(self, stage_name: str) -> Stage | None:
        """The first stage before stage_name that isn't DONE, if any

        Args:
            stage_name (str): stage name

        Raises:
            ValueError: Can't find supplied stage

        Returns:
            Stage | None: the first earlier stage that isn't DONE, or None if
            they all are (or stage_name is the first stage)
        """
        self._stage(stage_name)
        earlier = self.stages[: self.stage_names.index(stage_name)]
        return next((s for s in earlier if s.state.status != StageStatus.DONE), None)

    def is_lost(self, stage_name: str) -> bool:
        """Check whether a submitted stage has no jobs left that will finish it.

        A stage is lost when it is SUBMITTED but none of its recorded jobs
        (setup, the CIME jobs once case.submit has reported them, and advance and
        fail once the setup job has submitted them) are still queued or running,
        so nothing in PBS will ever mark it DONE or FAILED. While its CIME jobs
        are running it isn't lost, so retrying it can't start a second CIME run
        on the same case. This covers a setup job killed before it submitted the advance
        and fail jobs (including every no_cime stage), and advance/fail jobs
        that ended or were deleted without updating the stage.

        A setup job PBS reports as UNKNOWN within _UNKNOWN_GRACE_SECONDS of
        submission counts as active, since qstat's cache may not have it yet.

        PBS is queried before the state file is re-read: a job saves the state
        before it exits, so any job PBS reports as finished has already written
        its result. The stage is only lost if it is still SUBMITTED on disk with
        the same job IDs; this run's stages are updated to match the disk.

        This is also how a crash in an earlier segment of a resubmitting CIME run
        (RESUBMIT > 0) shows up: the fail jobs only watch the last segment, and
        PBS deletes every later job (including the advance and fail jobs) along
        with the crashed one. Every segment's jobs are recorded (from
        case.submit's output), so the stage isn't lost while any segment is
        still queued or running.

        Known gaps (the stage is reported lost while its CIME run is going):
        a setup job killed between case.submit and record-cime-jobs (before
        CIME's job IDs are known), and stages submitted before advance/fail and
        CIME job IDs were recorded (old state files).

        Args:
            stage_name (str): name of the stage to check

        Raises:
            RuntimeError: if the scheduler query fails, so an outage is never
                mistaken for every job being gone

        Returns:
            bool: True if nothing in PBS will finish the stage
        """
        stage = self._stage(stage_name)
        if stage.state.status != StageStatus.SUBMITTED:
            return False

        recorded = (
            stage.state.job_id,
            stage.state.advance_job_id,
            *stage.state.fail_job_ids,
            *stage.state.cime_job_ids,
        )
        job_ids = [
            job_id for job_id in recorded if job_id and not job_id.startswith("DRY_")
        ]
        if not job_ids:
            # dry run: nothing was really submitted
            return False

        states = self.scheduler.query(job_ids)
        active = {JobState.QUEUED, JobState.RUNNING}
        if any(states.get(job_id, JobState.UNKNOWN) in active for job_id in job_ids):
            return False
        # a lagging qstat cache may not have the setup job yet. Only the setup
        # job needs this: it submits the advance and fail jobs before exiting, so
        # a snapshot that shows it finished also has them
        setup_job_id, submit_time = stage.state.job_id, stage.state.submit_time
        if (
            setup_job_id is not None
            and states.get(setup_job_id, JobState.UNKNOWN) is JobState.UNKNOWN
            and submit_time is not None
            and time.time() - submit_time < _UNKNOWN_GRACE_SECONDS
        ):
            return False

        # re-read the state now that PBS has been queried (see docstring)
        self.stages = ModelRun.load(self.root, scheduler=self.scheduler).stages
        fresh = self._stage(stage_name).state
        return fresh.status == StageStatus.SUBMITTED and recorded == (
            fresh.job_id,
            fresh.advance_job_id,
            *fresh.fail_job_ids,
            *fresh.cime_job_ids,
        )

    def _active_jobs(self, stage: Stage) -> list[str]:
        """The stage's recorded jobs (setup, advance, fail, and the CIME jobs)
        that the scheduler reports as queued or running

        Args:
            stage (Stage): stage

        Raises:
            RuntimeError: if the scheduler query fails

        Returns:
            list[str]: active job IDs, in recorded order
        """
        recorded = (
            stage.state.job_id,
            stage.state.advance_job_id,
            *stage.state.fail_job_ids,
            *stage.state.cime_job_ids,
        )
        job_ids = [
            job_id for job_id in recorded if job_id and not job_id.startswith("DRY_")
        ]
        return self._are_active(job_ids)

    def _are_active(self, job_ids: list[str]) -> list[str]:
        """Given an input list of job_ids, return the ones that are
        RUNNING or QUEUED

        Args:
            job_ids (list[str]): input job ID list

        Returns:
            list[str]: subset job_ids list
        """
        if not job_ids:
            return []
        states = self.scheduler.query(job_ids)
        active = {JobState.QUEUED, JobState.RUNNING}
        return [job_id for job_id in job_ids if states.get(job_id) in active]

    def _is_stale(self, stage: Stage, attempt: int | None, action: str) -> bool:
        """Whether a call from a job belongs to an older attempt of the stage
        (e.g. an advance job still queued when the stage was retried), so it
        should be ignored

        Args:
            stage (Stage): the stage the job belongs to
            attempt (int | None): the job's attempt, or None (job scripts written
                before attempts were recorded in them: not checked)
            action (str): what the job asked for, for the message

        Returns:
            bool: True if the call should be ignored
        """
        if attempt is None or attempt == stage.state.attempts:
            return False
        print(
            f"  {self.run_id} / {stage.config.name}: ignoring {action} from "
            f"attempt {attempt}; the stage is on attempt {stage.state.attempts}"
        )
        return True

    def _stage(self, name: str) -> Stage:
        """Get the Stage given an input name

        Args:
            name (str): stage.config.name

        Returns:
            Stage: stage
        """
        try:
            idx = self.stage_names.index(name)
        except ValueError as exc:
            raise ValueError(
                f"No stage named {name!r}. "
                f"Known stages: {[stage.config.name for stage in self.stages]}"
            ) from exc
        return self.stages[idx]

    def _next_stage(self, after: str) -> Stage | None:
        """Get the next stage given an input name

        Args:
            after (str): stage before the stage we want

        Raises:
            ValueError: Can't find supplied stage

        Returns:
            Stage | None: next Stage, or None if no more stages
        """
        try:
            idx = self.stage_names.index(after)
        except ValueError as exc:  # pragma: no cover
            # this branch is theoretically unreachable via the public API since callers
            # first go through _stage() which raises the same error so this is defensive
            # in case we ever call this without _stage first
            raise ValueError(
                f"No stage named {after!r}. " f"Known stages: {self.stage_names}"
            ) from exc
        return self.stages[idx + 1] if idx + 1 < len(self.stages) else None

    def _previous_stage(self, before: str) -> Stage | None:
        """Get the previous stage given an input name

        Args:
            before (str): stage before the stage we want

        Raises:
            ValueError: Can't find supplied stage

        Returns:
            Stage | None: previous Stage, or None if first stage
        """
        try:
            idx = self.stage_names.index(before)
        except ValueError as exc:  # pragma: no cover
            # defensive, like _next_stage: the only caller passes the name of
            # one of this run's own stages
            raise ValueError(
                f"No stage named {before!r}. " f"Known stages: {self.stage_names}"
            ) from exc
        return self.stages[idx - 1] if idx > 0 else None

    def _case_root_for(self, stage: Stage) -> Path:
        """Generate the case root name for this stage

        Args:
            stage (Stage): input Stage

        Returns:
            Path: path to stage's case root
        """
        if stage.config.case_root is not None:
            return stage.config.case_root
        return self.root / stage.config.name

    def lost_stages(self) -> list[str]:
        """Get the names of all lost stages (see is_lost). Queries the scheduler
        but doesn't change the state file

        Returns:
            list[str]: names of lost stages, in stage order
        """
        return [name for name in self.stage_names if self.is_lost(name)]

    def format_status(self, lost: Collection[str] = ()) -> str:
        """Format the status of the run that can be printed to the screen

        Args:
            lost (Collection[str], optional): names of stages to show as lost
                instead of their recorded status, e.g. from lost_stages().
                Defaults to none

        Returns:
            str: status text
        """
        icons = {
            StageStatus.PENDING: "·",
            StageStatus.SUBMITTED: "...",
            StageStatus.DONE: "✓",
            StageStatus.FAILED: "✗",
        }
        lines = [f"Run: {self.run_id} ({self.root})"]
        for stage in self.stages:
            is_lost = stage.config.name in lost
            icon = "?" if is_lost else icons[stage.state.status]
            status = "lost" if is_lost else stage.state.status.value
            job = f" [{stage.state.job_id}]" if stage.state.job_id else ""
            # only show attempts if the stage has been retried at least once
            attempts = (
                f" attempts={stage.state.attempts}" if stage.state.attempts > 1 else ""
            )
            lines.append(
                f" {icon} {stage.config.name:<20}  {status:<10}{job}{attempts}"
            )
        return "\n".join(lines)

    def submit(self, dry_run: bool = False) -> str | None:
        """Submit the first pending stage.

        Args:
            dry_run (bool, optional): If True, only print text to screen and don't
            submit anything. Defaults to False.

        Returns:
            str | None: PBS job ID of the submitted setup job, or None if nothing
            was submitted (the first stage isn't pending)
        """
        first = self.stages[0]
        if first.state.status != StageStatus.PENDING:
            # report the existing job here, and return None so it isn't taken
            # (and printed) as a new submission
            job = f", job {first.state.job_id}" if first.state.job_id else ""
            print(
                f"  {self.run_id}: skipping submit (first stage is "
                f"{first.state.status.value}{job})"
            )
            return None
        self._validate_stages()
        return self._submit_stage(first, dry_run=dry_run)

    def fail(self, stage_name: str, attempt: int | None = None):
        """Mark a stage as failed (called from the ERR trap and fail jobs).

        Args:
            stage_name (str): stage name
            attempt (int | None, optional): attempt of the stage the calling job
                belongs to; a call from an older attempt is ignored. Defaults to
                None (no check, as in job scripts written before attempts)
        """
        stage = self._stage(stage_name)
        if self._is_stale(stage, attempt, "fail"):
            return
        if stage.state.status not in (StageStatus.SUBMITTED, StageStatus.DONE):
            raise ValueError(
                f"Stage {stage.config.name!r} is {stage.state.status.value} "
                "- can only fail SUBMITTED or DONE stages."
            )
        stage.state.status = StageStatus.FAILED
        stage.state.end_time = time.time()
        self.save()
        print(f"  {self.run_id} / {stage_name}: FAILED")

        try:
            cime_jobs = self._are_active(stage.state.cime_job_ids)
            if cime_jobs:
                self.scheduler.cancel(cime_jobs)
                print(
                    f"  {self.run_id} / {stage_name}: canceled CIME jobs {', '.join(cime_jobs)}"
                )
        except RuntimeError:
            print(
                f"Problem canceling or querying CIME jobs "
                f"for stage {stage_name}. "
                f"Cancel them with `meristem run cancel --root {self.root}`"
            )

    def record_cime_jobs(
        self,
        stage_name: str,
        job_ids: str,
        attempt: int | None = None,
        submit_log: Path | None = None,
    ) -> list[str]:
        """Record the CIME jobs case.submit queued for a stage, so they're known
        even if the setup job fails before submitting the advance and fail jobs
        Called from the setup job script right after case.submit

        With RESUBMIT > 0, case.submit --resubmit-immediate queues every segment
        but JOB_IDS only lists the last segment's jobs, so the earlier segments'
        jobs are read from case.submit's output, which logs every job it submits

        Args:
            stage_name (str): name of stage
            job_ids (str): the case's JOB_IDS, e.g.
                "case.run:123.desched1, case.st_archive:124.desched1"
            attempt (int | None, optional): attempt of the stage the calling job
                belongs to; a call from an older attempt is ignored. Defaults to
                None (no check)
            submit_log (Path | None, optional): file holding case.submit's output.
                Defaults to None (only JOB_IDS is recorded)

        Returns:
            list[str]: the recorded job IDs ([] if ignored or JOB_IDS has none)
        """
        stage = self._stage(stage_name)
        if self._is_stale(stage, attempt, "record-cime-jobs"):
            return []
        last_segment = _CIME_JOB_ID_RE.findall(job_ids)
        logged = _read_submitted_job_ids(submit_log) if submit_log else []
        unlogged = [job_id for job_id in last_segment if job_id not in logged]
        if submit_log is not None and unlogged:
            print(
                f"WARNING: {self.run_id} / {stage_name}: JOB_IDS lists {unlogged} "
                f"but case.submit's output ({submit_log}) doesn't. Only the jobs "
                "in JOB_IDS are tracked, so with RESUBMIT > 0 cancel and retry "
                "can't see the earlier segments' jobs."
            )
        stage.state.cime_job_ids = list(dict.fromkeys([*logged, *last_segment]))
        self.save()
        print(f"  {self.run_id} / {stage_name}: CIME jobs {stage.state.cime_job_ids}")
        return list(stage.state.cime_job_ids)

    def submit_advance(
        self,
        stage_name: str,
        cime_job_id: str,
        dry_run: bool = False,
        attempt: int | None = None,
    ) -> str | None:
        """Write the advance script with the CIME job ID and submit it
        Called from the setup job script after case.submit completes

        Args:
            stage_name (str): name of stage
            cime_job_id (str): CIME job ID
            dry_run (bool, optional): If True, only print text to screen and don't
            submit anything. Defaults to False.
            attempt (int | None, optional): attempt of the stage the calling job
                belongs to; a call from an older attempt is ignored. Defaults to
                None (no check)

        Returns:
            str | None: PBS job ID of the advance script, or None if ignored
        """
        stage = self._stage(stage_name)
        if self._is_stale(stage, attempt, "submit-advance"):
            return None
        job_file = self._write_advance_script(stage, cime_job_id)
        if dry_run:
            print(f"  {self.run_id} / {stage_name}: dry run, wrote {job_file}")
            return f"DRY_advance_{self.run_id}_{stage_name}"
        job_id = self.scheduler.submit(job_file)
        stage.state.advance_job_id = job_id
        self.save()
        print(
            f"  {self.run_id} / {stage_name}: advance job submitted {job_id} "
            f"(afterok:{cime_job_id})"
        )
        return job_id

    def submit_fail(
        self,
        stage_name: str,
        cime_job_ids: str | list[str],
        dry_run: bool = False,
        attempt: int | None = None,
    ) -> list[str]:
        """Write and submit one fail script per CIME job ID
        This is so that if our CIME job crashes we can fail the stage
        Called from the setup job script after case.submit completes

        One fail job per CIME job is needed because PBS deletes (rather than
        runs) an afternotok job whose dependency was itself deleted: if
        case.run crashes, st_archive is deleted along with anything waiting on
        it. At most one of these fail jobs ever runs, since a failed job takes
        every job after it in the chain down with it.

        Args:
            stage_name (str): name of stage
            cime_job_ids (str | list[str]): CIME job ID(s), e.g. case.run and
                case.st_archive. Duplicates are submitted once
            dry_run (bool, optional): If True, only print text to screen and don't
            submit anything. Defaults to False.
            attempt (int | None, optional): attempt of the stage the calling job
                belongs to; a call from an older attempt is ignored. Defaults to
                None (no check)

        Returns:
            list[str]: PBS job IDs of the fail scripts ([] if ignored)
        """
        stage = self._stage(stage_name)
        if self._is_stale(stage, attempt, "submit-fail"):
            return []
        if isinstance(cime_job_ids, str):
            cime_job_ids = [cime_job_ids]
        cime_job_ids = list(dict.fromkeys(cime_job_ids))
        if not cime_job_ids:
            raise ValueError("submit_fail needs at least one CIME job ID")

        if dry_run:
            job_ids = []
            for idx, cime_job_id in enumerate(cime_job_ids, start=1):
                suffix = f"_fail_{idx}" if len(cime_job_ids) > 1 else "_fail"
                job_file = self._write_fail_script(stage, cime_job_id, suffix)
                print(f"  {self.run_id} / {stage_name}: dry run, wrote {job_file}")
                job_ids.append(f"DRY{suffix}_{self.run_id}_{stage_name}")
            return job_ids

        stage.state.fail_job_ids = []
        for idx, cime_job_id in enumerate(cime_job_ids, start=1):
            # a single fail job keeps the plain _fail name
            suffix = f"_fail_{idx}" if len(cime_job_ids) > 1 else "_fail"
            job_file = self._write_fail_script(stage, cime_job_id, suffix)
            job_id = self.scheduler.submit(job_file)
            # save after each one so a later qsub failure keeps what was submitted
            stage.state.fail_job_ids.append(job_id)
            self.save()
            print(
                f"  {self.run_id} / {stage_name}: fail job submitted {job_id} "
                f"(afternotok:{cime_job_id})"
            )
        return list(stage.state.fail_job_ids)

    def advance(
        self,
        completed_stage_name: str,
        dry_run: bool = False,
        attempt: int | None = None,
    ) -> str | None:
        """Advance the pipeline and submit the next stage

        Args:
            completed_stage_name (str): completed stage name
            dry_run (bool, optional): If True, only print text to screen and don't
            submit anything. Defaults to False.
            attempt (int | None, optional): attempt of the stage the calling job
                belongs to; a call from an older attempt is ignored, so a stale
                advance job can't finish a retried stage. Defaults to None (no
                check)

        Returns:
            str | None: PBS job ID of the advance script, or None if all stages
            complete or the call was ignored
        """
        stage = self._stage(completed_stage_name)
        if self._is_stale(stage, attempt, "advance"):
            return None
        if stage.state.status != StageStatus.SUBMITTED:
            raise ValueError(
                f"Stage {stage.config.name!r} is {stage.state.status.value} "
                "— can only advance SUBMITTED stages."
            )
        if dry_run:
            next_stage = self._next_stage(completed_stage_name)
            if next_stage is None:
                print(
                    f"  {self.run_id}: dry run, no stages after {completed_stage_name}"
                )
                return None
            return self._submit_stage(next_stage, dry_run=True)

        stage.state.status = StageStatus.DONE
        stage.state.end_time = time.time()
        self.save()
        print(f"  {self.run_id} / {completed_stage_name}: DONE")

        next_stage = self._next_stage(completed_stage_name)
        if next_stage is None:
            print(f" {self.run_id}: all stages complete!")
            return None
        try:
            return self._submit_stage(next_stage, dry_run=dry_run)
        except Exception:
            # the next stage couldn't be submitted (e.g. its script is missing,
            # or qsub failed); mark it FAILED so the stall shows in status and a
            # plain retry resubmits it. A stage that isn't PENDING (already
            # submitted, done, or failed) is left as it is
            if next_stage.state.status is StageStatus.PENDING:
                next_stage.state.status = StageStatus.FAILED
                self.save()
                print(
                    f"  {self.run_id} / {next_stage.config.name}: FAILED "
                    "(couldn't be submitted)"
                )
            raise

    def retry(
        self,
        stage_name: str | None,
        dry_run: bool = False,
        skip_script: bool = False,
        lost: bool = False,
    ) -> str | None:
        """Reset a failed or stuck stage and resubmit it.

        Args:
            stage_name (str | None): stage name
            dry_run (bool, optional): If True, only print text to screen and don't
            submit anything. Defaults to False.
            skip_script (bool, optional): If True, just submit and don't run the script.
            Defaults to False
            lost (bool, optional): If True, retry a SUBMITTED stage that is lost
            (see is_lost), marking it FAILED first. Defaults to False

        Raises:
            ValueError: if the stage can't be retried, or lost is True and the
            stage isn't lost (so a running stage is never resubmitted)
            ValueError: if a stage before it isn't DONE
            ValueError: if the stage is FAILED but jobs from that attempt are
            still queued or running
            RuntimeError: if the scheduler query for those jobs fails
            ValueError: if this or a later stage's config is invalid (e.g. its
            script is missing); the stage is left as it was

        Returns:
            str | None: PBS job ID of the setup script, or None if all stages complete
        """
        stage = self._stage(stage_name) if stage_name else self.current_stage
        if stage is None:
            print(f"  {self.run_id}: nothing to retry")
            return None
        if lost:
            name = stage.config.name
            if not self.is_lost(name):
                raise ValueError(
                    f"Stage {name!r} is not lost — can only retry with lost=True "
                    "a SUBMITTED stage with no jobs still queued or running."
                )
            # is_lost re-read the state file, so look the stage up again
            stage = self._stage(name)
        elif stage.state.status not in (StageStatus.PENDING, StageStatus.FAILED):
            raise ValueError(
                f"Stage {stage.config.name!r} is {stage.state.status.value} "
                "— can only retry PENDING or FAILED stages."
            )
        # a named stage can be a later one: it mustn't start on unfinished input
        blocking = self.unfinished_before(stage.config.name)
        if blocking is not None:
            raise ValueError(
                f"Can't retry {stage.config.name!r} before {blocking.config.name!r} "
                f"is done (it's {blocking.state.status.value}); retry "
                f"{blocking.config.name!r} first."
            )
        if stage.state.status is StageStatus.FAILED:
            # e.g. the setup job failed after case.submit: its CIME and advance
            # jobs are still queued, and a new attempt would run alongside them
            active = self._active_jobs(stage)
            if active:
                raise ValueError(
                    f"Stage {stage.config.name!r} failed, but jobs from that "
                    f"attempt are still queued or running: {active}. Wait for "
                    "them to finish or qdel them, then retry."
                )
        self._validate_stages(start=stage.config.name)
        if dry_run:
            return self._dry_run_stage(stage, skip_script=skip_script)

        if lost:
            # go through FAILED: SUBMITTED -> PENDING isn't an allowed transition
            stage.state.status = StageStatus.FAILED
            print(f"  {self.run_id} / {stage.config.name}: lost, marked FAILED")
        stage.state.status = StageStatus.PENDING
        stage.state.end_time = None
        stage.state.submit_time = None
        stage.state.job_id = None
        stage.state.advance_job_id = None
        stage.state.fail_job_ids = []
        stage.state.cime_job_ids = []
        self.save()
        return self._submit_stage(stage, dry_run=dry_run, skip_script=skip_script)

    def cancel(self, dry_run: bool = False) -> list[str]:
        """Cancel a current run's stages/jobs

        Args:
            dry_run (bool, optional): Do not actually cancel, just print what
                job_ids would be canceled. Defaults to False.

        Returns:
            list[str]: list of canceled job IDs
        """

        active_jobs = {}
        for stage in self.stages:
            job_list = self._active_jobs(stage)
            if job_list:
                active_jobs[stage.config.name] = job_list
        if not active_jobs:
            print(f"{self.run_id}: no queued or running jobs to cancel")
            return []

        to_cancel = [job_id for ids in active_jobs.values() for job_id in ids]
        if dry_run:
            print(f" {self.run_id}: would cancel {', '.join(to_cancel)}")
            return to_cancel

        self.scheduler.cancel(to_cancel)
        for stage_name in active_jobs:
            stage = self._stage(stage_name)
            if stage.state.status is StageStatus.SUBMITTED:
                stage.state.status = StageStatus.FAILED
                stage.state.end_time = time.time()
                print(f" {self.run_id} / {stage_name}: cancelled, marked FAILED")
        self.save()

        return to_cancel

    def clean_plan(self, targets: Collection[Path]) -> CleanPlan:
        """Capture what a clean preview is about to ask permission to delete."""
        return CleanPlan(
            root=_file_identity(self.root),
            state=_file_identity(self.root / _STATE_FILE),
            targets={path: _file_identity(path) for path in targets},
        )

    def clean(
        self,
        stages: list[str] | None = None,
        include_archive: bool = False,
        cancel: bool = False,
        dry_run: bool = False,
        *,
        expected_plan: CleanPlan | None = None,
    ) -> list[Path]:
        """Clean (delete) directories and paths associated with input stages
        (or all if None supplied)

        with cancel, a job that was running may still be exiting; if the delete fails,
        run clean again

        Cleaning all stages deletes the state file last, then removes root only if
        nothing else is left in it; otherwise root is kept and what's left printed.

        Args:
            stages (list[str] | None, optional): Input stages to clean. Defaults to None.
                If None, cleans all stages
            include_archive (bool, optional): Also clean the archive (DOUT_S_ROOT)
                directories associated with these stages. Defaults to False.
                The run directory is always cleaned.
            cancel (bool, optional): If jobs are queued or running, cancel them first
                instead of raising, as `cancel` does: every queued or running job of
                the run is canceled and submitted stages are marked failed.
                Defaults to False.
            dry_run (bool, optional): Do not actually delete anything, just list what would
                be deleted. Defaults to False.

        Raises:
            ValueError: Some jobs are still running and cancel is False
            ValueError if a name in stages isn't a stage of this run;
            RuntimeError if the scheduler query or cancel fails, or xmlquery fails.

        Returns:
            list[Path]: List of paths cleaned or what would be cleaned (if dry_run=True),
            not counting root
        """

        selected = self._select_stages(stages)
        active = [job for stage in selected for job in self._active_jobs(stage)]
        if active and not cancel:
            raise ValueError(
                f"{self.run_id} has some jobs still queued or running: {active}. "
                f"Cancel them first with "
                f"`meristem run cancel --root {self.root}`, or clean with --cancel"
            )

        targets = self._clean_targets(stages, include_archive)
        if dry_run:
            return targets

        if expected_plan is not None:
            current_plan = self.clean_plan(targets)
            if (
                current_plan.root != expected_plan.root
                or current_plan.state != expected_plan.state
            ):
                raise ValueError("Run changed since the clean preview; rerun clean.")
            if current_plan.targets != expected_plan.targets:
                raise ValueError(
                    "Clean targets changed since the preview; rerun clean."
                )

        if active:
            self.cancel()

        for path in targets:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            elif path.exists() or path.is_symlink():
                path.unlink()
        if stages is None:
            remove_root_if_empty(self.root)

        return targets

    def _submit_stage(
        self,
        stage: Stage,
        dry_run: bool = False,
        skip_script: bool = False,
    ) -> str:
        """Actually submit a stage

        Args:
            stage (Stage): stage
            dry_run (bool, optional): If True, only print text to screen and don't
            submit anything. Defaults to False.
            skip_script (bool, optional): If True, just submit and don't run the script.
                Defaults to False

        Raises:
            ValueError: Can only submit PENDING stages (checked before submitting)

        Returns:
            str: job ID of submitted script job
        """

        # validation and submission
        stage.config.validate()
        _check_submittable(stage)
        if dry_run:
            return self._dry_run_stage(stage, skip_script)
        job_file = self._write_job_script(stage, skip_script)
        job_id = self.scheduler.submit(job_file)

        # record successful submission
        stage.state.job_id = job_id
        stage.state.status = StageStatus.SUBMITTED
        stage.state.submit_time = time.time()
        stage.state.increment_attempts()
        self.save()
        print(f"{self.run_id} / {stage.config.name}: submitted {job_id}")
        return job_id

    def _dry_run_stage(
        self,
        stage: Stage,
        skip_script: bool = False,
    ) -> str:
        """Write a stage's job script without submitting it or changing any state

        Args:
            stage (Stage): stage
            skip_script (bool, optional): If True, the script won't run the user's
                script. Defaults to False

        Returns:
            str: synthetic DRY_ job ID
        """
        job_file = self._write_job_script(stage, skip_script)
        print(f"  {self.run_id} / {stage.config.name}: dry run, wrote {job_file}")
        return f"DRY_{self.run_id}_{stage.config.name}"

    def _write_job_script(self, stage: Stage, skip_script: bool = False) -> Path:
        """Write the setup job script for one stage.

        The script:
        1. Runs the user's setup script (creates/configures/builds the CIME case)
        2. Submits the CIME case, captures its final PBS job ID
        3. Calls meristem run submit-advance, which writes and submits the
             advance script in Python with the CIME job ID already baked in

        Args:
            stage (Stage): input Stage
            depend_job_id (str | None, optional): Depend Job ID. Defaults to None.
            skip_script (bool, optional): If True, skips the script and just submits

        Returns:
            Path: path to job script
        """
        case_root = self._case_root_for(stage)
        previous_stage = self._previous_stage(stage.config.name)
        previous_case_root = (
            self._case_root_for(previous_stage) if previous_stage else None
        )
        # CIME names a case after the basename of its case directory
        previous_case = previous_case_root.name if previous_case_root else ""

        job_name = f"{self.run_id}_{stage.config.name}"
        job_file = self.root / f"{job_name}.pbs"
        extra = "\n".join(f"#PBS {d}" for d in stage.config.extra_pbs)

        log_file = self.root / f"{job_name}.log"

        template = _ENV.get_template("submit_script_template.txt")
        template = template.render(
            meristem=meristem_cmd(),
            job_name=job_name,
            queue=stage.config.queue,
            select=stage.config.select,
            ncpus=stage.config.ncpus,
            memory=stage.config.memory,
            walltime=stage.config.walltime,
            project=self.project,
            log_file=log_file,
            email=self.email,
            extra=extra,
            root=self.root,
            name=stage.config.name,
            previous_case=previous_case,
            previous_case_root=previous_case_root or "",
            run_id=self.run_id,
            script=stage.config.script,
            case_root=case_root,
            cime=not stage.config.no_cime,
            skip_script=skip_script,
            submit_args=stage.config.submit_args,
            command=stage.config.command,
            post_command=stage.config.post_command,
            # written before the job is submitted, which starts the next attempt
            attempt=stage.state.attempts + 1,
        )
        job_file.write_text(template, encoding="utf-8")
        return job_file

    def _write_advance_script(self, stage: Stage, cime_job_id: str) -> Path:
        """Write the advance job script with the real CIME job ID already in
        the afterok dependency line

        Args:
            stage (Stage): Stage to advance
            cime_job_id (str): CIME job ID

        Returns:
            Path: path to script
        """
        job_name = f"{self.run_id}_{stage.config.name}_advance"
        job_file = self.root / f"{job_name}.pbs"
        log_file = self.root / f"{job_name}.log"

        template = _ENV.get_template("advance_script_template.txt")
        template = template.render(
            meristem=meristem_cmd(),
            job_name=job_name,
            queue=self.helper_queue or stage.config.queue,
            project=self.project,
            log_file=log_file,
            email=self.email,
            cime_job_id=cime_job_id,
            root=self.root,
            stage_name=stage.config.name,
            attempt=stage.state.attempts,
        )
        job_file.write_text(template, encoding="utf-8")
        return job_file

    def _write_fail_script(
        self, stage: Stage, cime_job_id: str, suffix: str = "_fail"
    ) -> Path:
        """Write the fail job script with the real CIME job ID already in
        the afternotok dependency line

        Args:
            stage (Stage): Stage to fail
            cime_job_id (str): CIME job ID
            suffix (str, optional): appended to the job and file name, so each
                fail job of a stage gets its own script. Defaults to "_fail".

        Returns:
            Path: path to script
        """
        job_name = f"{self.run_id}_{stage.config.name}{suffix}"
        job_file = self.root / f"{job_name}.pbs"
        log_file = self.root / f"{job_name}.log"

        template = _ENV.get_template("fail_script_template.txt")
        template = template.render(
            meristem=meristem_cmd(),
            job_name=job_name,
            queue=self.helper_queue or stage.config.queue,
            project=self.project,
            log_file=log_file,
            email=self.email,
            cime_job_id=cime_job_id,
            root=self.root,
            stage_name=stage.config.name,
            attempt=stage.state.attempts,
        )
        job_file.write_text(template, encoding="utf-8")
        return job_file

    def _clean_targets(
        self, stages: list[str] | None = None, include_archive: bool = False
    ) -> list[Path]:
        """Determine files and directories to delete

        Args:
            stages (list[str] | None, optional): stage names to clean. Defaults to None.
                If None, cleans all stages.
            include_archive (bool, optional): Whether or not to also delete the case
                archive directory. Defaults to False.

        Returns:
            list[Path]: list of paths to delete
        """

        to_clean = []
        selected = self._select_stages(stages)
        for stage in selected:
            case_root = self._case_root_for(stage)

            if (case_root / "xmlquery").is_file():
                variables = ["RUNDIR", "DOUT_S_ROOT"] if include_archive else ["RUNDIR"]
                for var in variables:
                    output = Path(
                        run_command(["./xmlquery", var, "--value"], case_root)
                    )
                    # only a dir named for this case, never a shared one (e.g. EXEROOT)
                    if case_root.name in output.parts and output.exists():
                        to_clean.append(output)

            if case_root.exists():
                to_clean.append(case_root)

            pattern = re.compile(
                rf"^{re.escape(self.run_id)}_{re.escape(stage.config.name)}"
                r"(_advance|_fail(_\d+)?)?\.(pbs|log)$"
            )
            for path in sorted(self.root.iterdir()):
                if pattern.match(path.name):
                    to_clean.append(path)

        # the state file goes last, so a clean that fails partway can be rerun;
        # root itself isn't a target: clean removes it only if it's then empty
        if stages is None:
            to_clean.append(self.root / _STATE_FILE)

        return to_clean

    def _select_stages(self, stages: list[str] | None = None) -> list[Stage]:
        """Return a list of Stages given an input stage name list (or all stages in run)

        Args:
            stages (list[str] | None, optional): List of stage names. Defaults to None.

        Returns:
            list[Stage]: list of Stages for this run
        """
        if stages is None:
            return list(self.stages)
        return [self._stage(name) for name in stages]


def _check_submittable(stage: Stage) -> None:
    """Check a stage can be submitted, before its job is: only a PENDING stage
    can become SUBMITTED (retry resets a FAILED one to PENDING first)

    Args:
        stage (Stage): stage

    Raises:
        ValueError: stage isn't PENDING
    """
    if stage.state.status is not StageStatus.PENDING:
        raise ValueError(
            f"Stage {stage.config.name!r} is {stage.state.status.value} "
            "- can only submit PENDING stages (retry resubmits a FAILED one)."
        )


def _validate_config(config: dict) -> None:
    """Raise a descriptive ValueError for any missing or invalid config keys.

    Args:
        config: raw config dictionary (from YAML or passed directly)

    Raises:
        ValueError: if the config is empty or not a mapping (e.g. an empty YAML
        file), or any required key is absent or malformed
    """
    # an empty YAML file (or only comments) loads as None
    if config is None:
        raise ValueError("run config is empty.")
    if not isinstance(config, dict):
        raise ValueError(
            "run config must be a mapping of keys to values, "
            f"got {type(config).__name__}."
        )
    missing = _REQUIRED_CONFIG_KEYS - config.keys()
    if missing:
        raise ValueError(
            f"Config is missing required key(s): {sorted(missing)}. "
            f"Required keys are: {sorted(_REQUIRED_CONFIG_KEYS)}"
        )
    if not isinstance(config["stages"], list):
        raise ValueError(
            f"Config key 'stages' must be a list, got {type(config['stages']).__name__!r}."
        )
    if len(config["stages"]) == 0:
        raise ValueError("Config key 'stages' must not be empty.")
    # command is for meristem's own setup steps (e.g. ensemble prepare); a
    # user's setup belongs in a script
    with_command = [
        stage.get("name", idx)
        for idx, stage in enumerate(config["stages"])
        if isinstance(stage, dict) and "command" in stage
    ]
    if with_command:
        raise ValueError(
            f"stage(s) {with_command} set 'command', which is reserved for "
            "meristem's own setup steps; use a setup script instead."
        )

    with_post_command = [
        stage.get("name", idx)
        for idx, stage in enumerate(config["stages"])
        if isinstance(stage, dict) and "post_command" in stage
    ]
    if with_post_command:
        raise ValueError(
            f"stage(s) {with_post_command} set 'post_command', which is reserved for "
            "meristem's own finalize scripts."
        )


def _load_config(config: Path | str | dict) -> dict:
    """Normalise *config* to a plain dict.

    Args:
        config: a dict, or a path to a YAML file.

    Returns:
        A plain dict with the config contents.

    Raises:
        TypeError: if *config* is not a dict, str, or Path.
    """
    if isinstance(config, dict):
        return config
    if isinstance(config, (str, Path)):
        with open(config, encoding="utf-8") as f:
            raw = os.path.expandvars(f.read())
            return yaml.safe_load(raw)
    raise TypeError(
        f"config must be a dict, str, or Path, got {type(config).__name__!r}."
    )


def _read_submitted_job_ids(submit_log: Path) -> list[str]:
    """Every job ID case.submit logged as submitted, in order

    Args:
        submit_log (Path): file holding case.submit's output

    Returns:
        list[str]: job IDs; [] if the file can't be read
    """
    try:
        text = Path(submit_log).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return _SUBMITTED_JOB_ID_RE.findall(text)
