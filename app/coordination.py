"""Startup coordination: barrier rounds before a training job rejoins.

Before continued training can start, every training process must finish
loading its own checkpoint shard and only then may all ranks join the same
communication group together.  A *coordination round* brokers that barrier:

* the scheduler opens a round on a completed reshard job and gets one
  process-instance number per rank — instance numbers are unique **within the
  round and never reused**, even after the process on a rank is replaced;
* each instance reports its loaded checkpoint by (round, rank, instance);
  a repeated report counts exactly once;
* replacing the process on a rank retires that rank's current instance: its
  confirmation is revoked and any report the retired instance delivers later
  is rejected;
* the moment every rank is confirmed, the full roster is published once;
  after publication replacements are refused.

All mutating operations are serialised by a single lock, which makes the
confirm/replace race linearisable: when the last confirmation and a
replacement race, either the roster is published first (the replacement is
rejected) or the replacement lands first (the round waits for the new
instance).  Every state change is rewritten atomically to disk, so the
current waiting set or the published roster survives a service restart and
can be queried again.

On-disk layout::

    <output_root>/<job_id>/rounds/round-000001.json
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .jobs import Job

ROUND_DIR_NAME = "rounds"
ROUND_FILE_FMT = "round-{:06d}.json"

# Round lifecycle.
STATUS_WAITING = "waiting"
STATUS_PUBLISHED = "published"


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CoordinationError(RuntimeError):
    """Base class for coordination rule violations."""


class RoundNotFound(CoordinationError):
    """The round does not exist for this job."""


class RankOutOfRange(CoordinationError):
    """The rank is outside the round's world size."""


class JobNotReady(CoordinationError):
    """A round can only be opened on a fully completed reshard job."""


class ActiveRoundExists(CoordinationError):
    """Another round for this job is still waiting for confirmations."""


class RosterPublished(CoordinationError):
    """The round is closed: the roster was already published."""


class InstanceStale(CoordinationError):
    """The instance was replaced; its reports no longer have any effect."""


class InstanceUnknown(CoordinationError):
    """The instance number was never assigned to the rank in this round."""


# Exceptions that map to 404 on the HTTP layer; every other coordination
# error is a rule conflict and maps to 409.
NOT_FOUND_ERRORS = (RoundNotFound, RankOutOfRange)


@dataclass
class RankSlot:
    """The current process instance of one rank and its barrier state."""

    rank: int
    instance: int
    confirmed: bool = False
    confirmed_at: str | None = None
    # Every instance this rank has ever held in the round. Kept so a late
    # report from a replaced process can be told apart from an unknown one.
    retired_instances: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "instance": self.instance,
            "confirmed": self.confirmed,
            "confirmed_at": self.confirmed_at,
            "retired_instances": list(self.retired_instances),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RankSlot":
        return cls(
            rank=int(data["rank"]),
            instance=int(data["instance"]),
            confirmed=bool(data.get("confirmed", False)),
            confirmed_at=data.get("confirmed_at"),
            retired_instances=[int(x) for x in data.get("retired_instances", [])],
        )


@dataclass
class Round:
    round_id: int
    job_id: str
    world_size: int
    # Monotonic counter for allocating fresh, never-reused instance numbers.
    next_instance: int
    ranks: list[RankSlot]
    status: str = STATUS_WAITING  # waiting | published
    published_at: str | None = None
    created_at: str = field(default_factory=_utcnow)
    updated_at: str = field(default_factory=_utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "job_id": self.job_id,
            "world_size": self.world_size,
            "next_instance": self.next_instance,
            "status": self.status,
            "published_at": self.published_at,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "ranks": [s.to_dict() for s in self.ranks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Round":
        return cls(
            round_id=int(data["round_id"]),
            job_id=str(data["job_id"]),
            world_size=int(data["world_size"]),
            next_instance=int(data["next_instance"]),
            ranks=[RankSlot.from_dict(s) for s in data["ranks"]],
            status=str(data.get("status", STATUS_WAITING)),
            published_at=data.get("published_at"),
            created_at=str(data.get("created_at", _utcnow())),
            updated_at=str(data.get("updated_at", _utcnow())),
        )

    @property
    def confirmed_ranks(self) -> int:
        return sum(1 for s in self.ranks if s.confirmed)

    @property
    def waiting_ranks(self) -> list[int]:
        return [s.rank for s in self.ranks if not s.confirmed]

    def is_published(self) -> bool:
        return self.status == STATUS_PUBLISHED


class CoordinationStore:
    """Persists coordination rounds under the reshard output root.

    Thread-safe: one lock serialises every mutation so a confirmation and a
    replacement can never interleave.  Each mutation is flushed to its own
    JSON file via a temp file + atomic replace.
    """

    def __init__(self, output_root: Path):
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)
        # Reentrant: helpers like active_round()/list_for() are also called
        # from inside already-locked mutations (start_round, latest).
        self._lock = threading.RLock()
        self._rounds: dict[tuple[str, int], Round] = {}
        self._load_all()

    # ------------------------------------------------------------------ storage

    def _round_dir(self, job_id: str) -> Path:
        return self.output_root / job_id / ROUND_DIR_NAME

    def _round_path(self, job_id: str, round_id: int) -> Path:
        return self._round_dir(job_id) / ROUND_FILE_FMT.format(round_id)

    def _load_all(self) -> None:
        if not self.output_root.is_dir():
            return
        for job_dir in sorted(self.output_root.iterdir()):
            round_dir = job_dir / ROUND_DIR_NAME
            if not round_dir.is_dir():
                continue
            for entry in sorted(round_dir.iterdir()):
                if not entry.is_file() or entry.suffix != ".json":
                    continue
                try:
                    rnd = Round.from_dict(json.loads(entry.read_text(encoding="utf-8")))
                except (OSError, ValueError, KeyError):
                    continue  # corrupt round file: ignore, never crash startup
                self._rounds[(rnd.job_id, rnd.round_id)] = rnd

    def _save(self, rnd: Round) -> None:
        rnd.updated_at = _utcnow()
        round_dir = self._round_dir(rnd.job_id)
        round_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(rnd.to_dict(), indent=2) + "\n"
        target = self._round_path(rnd.job_id, rnd.round_id)
        fd, tmp = tempfile.mkstemp(dir=round_dir, prefix=".round-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    # ------------------------------------------------------------------ helpers

    def _must_round(self, job_id: str, round_id: int) -> Round:
        rnd = self._rounds.get((job_id, round_id))
        if rnd is None:
            raise RoundNotFound(f"round {round_id} not found for job {job_id!r}")
        return rnd

    def _check_rank(self, rnd: Round, rank: int) -> RankSlot:
        if not 0 <= rank < rnd.world_size:
            raise RankOutOfRange(
                f"rank {rank} out of range for world_size {rnd.world_size}"
            )
        return rnd.ranks[rank]

    # ------------------------------------------------------------------ queries

    def get(self, job_id: str, round_id: int) -> Round:
        with self._lock:
            return self._must_round(job_id, round_id)

    def list_for(self, job_id: str) -> list[Round]:
        with self._lock:
            return sorted(
                (r for (jid, _), r in self._rounds.items() if jid == job_id),
                key=lambda r: r.round_id,
            )

    def latest(self, job_id: str) -> Round:
        rounds = self.list_for(job_id)
        if not rounds:
            raise RoundNotFound(f"no coordination rounds exist for job {job_id!r}")
        return rounds[-1]

    def active_round(self, job_id: str) -> Round | None:
        """The still-waiting round, if the job currently has one."""
        with self._lock:
            waiting = [
                r
                for (jid, _), r in self._rounds.items()
                if jid == job_id and r.status == STATUS_WAITING
            ]
            if not waiting:
                return None
            return max(waiting, key=lambda r: r.round_id)

    # ----------------------------------------------------------------- mutations

    def start_round(self, job: Job) -> Round:
        """Open a new barrier round for a completed reshard job.

        Rank ``r`` initially receives instance ``r + 1``; the per-round
        instance counter starts above those so replacements always get fresh
        numbers that are never reused.
        """
        with self._lock:
            if job.status != "done":
                raise JobNotReady(
                    f"job {job.job_id!r} is {job.status}: a coordination round "
                    "can only be opened once the reshard is done"
                )
            if self.active_round(job.job_id) is not None:
                raise ActiveRoundExists(
                    "a round is already waiting for confirmations on this job"
                )
            existing = [rid for (jid, rid) in self._rounds if jid == job.job_id]
            round_id = max(existing, default=0) + 1
            rnd = Round(
                round_id=round_id,
                job_id=job.job_id,
                world_size=job.world_size,
                next_instance=job.world_size + 1,
                ranks=[RankSlot(rank=r, instance=r + 1) for r in range(job.world_size)],
            )
            self._rounds[(job.job_id, round_id)] = rnd
            self._save(rnd)
            return rnd

    def confirm(self, job_id: str, round_id: int, rank: int, instance: int) -> Round:
        """Record that (rank, instance) finished loading its checkpoint.

        Idempotent for the rank's current instance; rejected for retired or
        never-assigned instances.  Publishes the roster exactly once when the
        last rank confirms.
        """
        with self._lock:
            rnd = self._must_round(job_id, round_id)
            slot = self._check_rank(rnd, rank)

            if rnd.is_published():
                # Idempotent re-report of the rostered instance; anything else
                # arrives after the barrier closed and is refused.
                if slot.instance == instance and slot.confirmed:
                    return rnd
                raise RosterPublished(
                    f"round {round_id} already published its roster; "
                    f"instance {instance} cannot confirm rank {rank} anymore"
                )

            if instance in slot.retired_instances:
                raise InstanceStale(
                    f"instance {instance} on rank {rank} was replaced; "
                    "its reports no longer take effect"
                )
            if instance != slot.instance:
                raise InstanceUnknown(
                    f"instance {instance} is not assigned to rank {rank} "
                    f"in round {round_id} (current instance: {slot.instance})"
                )

            if not slot.confirmed:  # repeated reports count exactly once
                slot.confirmed = True
                slot.confirmed_at = _utcnow()
                if all(s.confirmed for s in rnd.ranks):
                    # The lock guarantees publication is atomic with respect
                    # to concurrent replacements.
                    rnd.status = STATUS_PUBLISHED
                    rnd.published_at = _utcnow()
                self._save(rnd)
            return rnd

    def replace(self, job_id: str, round_id: int, rank: int) -> Round:
        """Swap the process on ``rank`` for a fresh instance.

        The old instance is retired and its confirmation revoked; the new
        instance gets a brand-new, never-used number and must confirm itself.
        Refused once the roster has been published.
        """
        with self._lock:
            rnd = self._must_round(job_id, round_id)
            slot = self._check_rank(rnd, rank)
            if rnd.is_published():
                raise RosterPublished(
                    f"roster for round {round_id} is already published; "
                    f"replacing rank {rank} is rejected"
                )
            slot.retired_instances.append(slot.instance)
            slot.instance = rnd.next_instance
            rnd.next_instance += 1
            slot.confirmed = False
            slot.confirmed_at = None
            self._save(rnd)
            return rnd
