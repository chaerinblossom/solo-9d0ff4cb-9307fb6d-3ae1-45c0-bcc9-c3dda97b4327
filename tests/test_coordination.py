"""Unit tests for the startup-coordination barrier store."""

from __future__ import annotations

import threading

import pytest

from app.coordination import (
    ActiveRoundExists,
    CoordinationError,
    CoordinationStore,
    InstanceStale,
    InstanceUnknown,
    JobNotReady,
    RankOutOfRange,
    RosterPublished,
    RoundNotFound,
    STATUS_PUBLISHED,
    STATUS_WAITING,
)
from app.engine import execute_job
from app.jobs import Job, JobStore, RankState, compute_job_id
from app.manifest import load_manifest
from app.plans import rank_intervals
from tests.conftest import write_source

TOTAL = 1000
STEP = 321
WORLD = 4


def make_done_job(tmp_path, world: int = WORLD) -> tuple[JobStore, Job]:
    source = tmp_path / "src"
    write_source(
        source,
        total=TOTAL,
        step=STEP,
        weight_bounds=[0, 400, TOTAL],
        momentum_bounds=[0, 250, 800, TOTAL],
    )
    store = JobStore(tmp_path / "out")
    manifest = load_manifest(source)
    job = Job(
        job_id=compute_job_id(source, manifest, world),
        source_dir=str(source),
        world_size=world,
        step=manifest.step,
        total_length=manifest.total_length,
        ranks=[
            RankState(rank=i, start=s, end=e)
            for i, (s, e) in enumerate(rank_intervals(manifest.total_length, world))
        ],
    )
    store.add(job)
    execute_job(store, job)
    assert job.status == "done"
    return store, job


def make_pending_job(store: JobStore, job: Job) -> Job:
    job.status = "failed"
    store.save(job)
    return job


class TestStartRound:
    def test_requires_completed_job(self, tmp_path):
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        make_pending_job(store, job)
        with pytest.raises(JobNotReady):
            coord.start_round(job)

    def test_initial_instance_numbers_and_unique_round_id(self, tmp_path):
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        rnd = coord.start_round(job)
        assert rnd.round_id == 1
        assert rnd.status == STATUS_WAITING
        assert [s.instance for s in rnd.ranks] == [1, 2, 3, 4]
        assert rnd.next_instance == WORLD + 1
        assert rnd.confirmed_ranks == 0
        assert rnd.waiting_ranks == [0, 1, 2, 3]

    def test_only_one_active_round_per_job(self, tmp_path):
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        coord.start_round(job)
        with pytest.raises(ActiveRoundExists):
            coord.start_round(job)

    def test_round_ids_increment_after_publication(self, tmp_path):
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        first = coord.start_round(job)
        for rank in range(WORLD):
            coord.confirm(job.job_id, first.round_id, rank, rank + 1)
        second = coord.start_round(job)
        assert second.round_id == first.round_id + 1
        assert [s.instance for s in second.ranks] == [1, 2, 3, 4]

    def test_unknown_round_and_rank(self, tmp_path):
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        coord.start_round(job)
        with pytest.raises(RoundNotFound):
            coord.get(job.job_id, 99)
        with pytest.raises(RankOutOfRange):
            coord.confirm(job.job_id, 1, WORLD, 1)
        with pytest.raises(RankOutOfRange):
            coord.replace(job.job_id, 1, -1)


class TestConfirm:
    def test_repeated_report_counts_once(self, tmp_path):
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        rnd = coord.start_round(job)
        for _ in range(3):
            rnd = coord.confirm(job.job_id, rnd.round_id, rank=2, instance=3)
        slot = rnd.ranks[2]
        assert slot.confirmed is True
        assert rnd.confirmed_ranks == 1
        first_ts = slot.confirmed_at
        # Idempotent re-report does not rewrite the timestamp.
        again = coord.confirm(job.job_id, rnd.round_id, rank=2, instance=3)
        assert again.ranks[2].confirmed_at == first_ts

    def test_unknown_instance_rejected(self, tmp_path):
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        rnd = coord.start_round(job)
        with pytest.raises(InstanceUnknown):
            coord.confirm(job.job_id, rnd.round_id, rank=0, instance=99)
        # Nothing got confirmed.
        assert coord.get(job.job_id, rnd.round_id).confirmed_ranks == 0

    def test_last_confirmation_publishes_once(self, tmp_path):
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        rnd = coord.start_round(job)
        for rank in range(WORLD - 1):
            rnd = coord.confirm(job.job_id, rnd.round_id, rank, rank + 1)
        assert rnd.status == STATUS_WAITING
        rnd = coord.confirm(job.job_id, rnd.round_id, WORLD - 1, WORLD)
        assert rnd.status == STATUS_PUBLISHED
        assert rnd.published_at is not None
        assert rnd.waiting_ranks == []
        # A repeated report after publication is an idempotent no-op.
        again = coord.confirm(job.job_id, rnd.round_id, WORLD - 1, WORLD)
        assert again.status == STATUS_PUBLISHED
        # A stale/foreign report after publication is refused.
        with pytest.raises(RosterPublished):
            coord.confirm(job.job_id, rnd.round_id, 0, instance=42)


class TestReplace:
    def test_revokes_only_that_rank_and_never_reuses_instance(self, tmp_path):
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        rnd = coord.start_round(job)
        # Confirm every rank, including rank 1 which will be replaced; the
        # roster is not published yet because rank 3 is still outstanding.
        for rank in range(WORLD - 1):
            coord.confirm(job.job_id, rnd.round_id, rank, rank + 1)
        rnd = coord.replace(job.job_id, rnd.round_id, rank=1)
        slot = rnd.ranks[1]
        assert slot.instance == WORLD + 1  # fresh number
        assert slot.retired_instances == [2]
        assert slot.confirmed is False
        assert rnd.confirmed_ranks == WORLD - 2
        assert rnd.waiting_ranks == [1, 3]
        # Other ranks keep their confirmations.
        assert all(rnd.ranks[r].confirmed for r in (0, 2))

        # Old instance reports again -> no effect.
        with pytest.raises(InstanceStale):
            coord.confirm(job.job_id, rnd.round_id, rank=1, instance=2)
        rnd = coord.get(job.job_id, rnd.round_id)
        assert rnd.ranks[1].confirmed is False

        # Unknown instance still rejected.
        with pytest.raises(InstanceUnknown):
            coord.confirm(job.job_id, rnd.round_id, rank=1, instance=3)

        # A second replacement gets yet another fresh number.
        rnd = coord.replace(job.job_id, rnd.round_id, rank=1)
        assert rnd.ranks[1].instance == WORLD + 2
        assert rnd.ranks[1].retired_instances == [2, WORLD + 1]

        # New instance confirms, then the last outstanding rank 3 confirms;
        # only then does the roster publish.
        rnd = coord.confirm(job.job_id, rnd.round_id, rank=1, instance=WORLD + 2)
        assert rnd.status == STATUS_WAITING
        rnd = coord.confirm(job.job_id, rnd.round_id, rank=3, instance=4)
        assert rnd.status == STATUS_PUBLISHED

        # Every instance number ever used in the round is distinct.
        used = [s.instance for s in rnd.ranks]
        retired = [i for s in rnd.ranks for i in s.retired_instances]
        assert len(used + retired) == len(set(used + retired))

    def test_replace_after_publication_rejected(self, tmp_path):
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        rnd = coord.start_round(job)
        for rank in range(WORLD):
            coord.confirm(job.job_id, rnd.round_id, rank, rank + 1)
        with pytest.raises(RosterPublished):
            coord.replace(job.job_id, rnd.round_id, rank=0)
        # Roster untouched.
        rnd = coord.get(job.job_id, rnd.round_id)
        assert rnd.ranks[0].instance == 1


class TestConcurrentReplaceVsLastConfirm:
    def test_race_is_linearisable_either_publish_or_wait(self, tmp_path):
        """The required race: replacement and the last confirmation concurrent.

        Either the roster is published first and the replacement is rejected,
        or the replacement lands first and the round waits for the new
        instance. No third outcome is allowed across many iterations. The GIL
        happens to favour one ordering, so both branches are additionally
        pinned deterministically below instead of relying on scheduling luck.
        """
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        iterations = 200
        outcomes = {"published_first": 0, "replaced_first": 0}

        for _ in range(iterations):
            rnd = coord.start_round(job)
            rid = rnd.round_id
            rank = WORLD - 1
            original = rank + 1
            # Confirm every rank but the last.
            for r in range(rank):
                coord.confirm(job.job_id, rid, r, r + 1)

            errors: list[Exception] = []
            start = threading.Barrier(2)

            def do_confirm() -> None:
                try:
                    start.wait()
                    coord.confirm(job.job_id, rid, rank, original)
                except CoordinationError as exc:
                    errors.append(exc)
                except threading.BrokenBarrierError:
                    pass  # test scaffolding only; never an app error

            def do_replace() -> None:
                try:
                    start.wait()
                    coord.replace(job.job_id, rid, rank)
                except CoordinationError as exc:
                    errors.append(exc)
                except threading.BrokenBarrierError:
                    pass

            t1 = threading.Thread(target=do_confirm)
            t2 = threading.Thread(target=do_replace)
            t1.start()
            t2.start()
            t1.join()
            t2.join()

            after = coord.get(job.job_id, rid)
            if after.status == STATUS_PUBLISHED:
                # Confirmation won: replacement must have been refused, and
                # the roster keeps the original instance.
                outcomes["published_first"] += 1
                assert len(errors) == 1
                assert isinstance(errors[0], RosterPublished)
                assert after.ranks[rank].instance == original
                assert after.ranks[rank].confirmed is True
            else:
                # Replacement won: the old confirmation must be stale/rejected
                # and the round must wait on the brand-new instance.
                outcomes["replaced_first"] += 1
                assert len(errors) == 1
                assert isinstance(errors[0], InstanceStale)
                slot = after.ranks[rank]
                assert slot.confirmed is False
                assert slot.instance != original
                assert original in slot.retired_instances
                assert after.waiting_ranks == [rank]

                # Round can still converge: new instance confirms -> roster.
                final = coord.confirm(job.job_id, rid, rank, slot.instance)
                assert final.status == STATUS_PUBLISHED
                assert final.ranks[rank].instance == slot.instance

        assert sum(outcomes.values()) == iterations

    def test_published_first_branch_deterministic(self, tmp_path):
        """Deterministic pin of the 'roster wins, replace is rejected' order."""
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        rnd = coord.start_round(job)
        rid = rnd.round_id
        for rank in range(WORLD):
            rnd = coord.confirm(job.job_id, rid, rank, rank + 1)
        assert rnd.status == STATUS_PUBLISHED
        with pytest.raises(RosterPublished):
            coord.replace(job.job_id, rid, rank=0)

    def test_replaced_first_branch_deterministic(self, tmp_path):
        """Deterministic pin of the 'replace wins, new ack is awaited' order."""
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        rnd = coord.start_round(job)
        rid = rnd.round_id
        for rank in range(WORLD - 1):
            coord.confirm(job.job_id, rid, rank, rank + 1)
        # Replace lands strictly before the last confirmation.
        rnd = coord.replace(job.job_id, rid, rank=WORLD - 1)
        fresh = rnd.ranks[WORLD - 1].instance
        # The original instance's report then arrives and is refused.
        with pytest.raises(InstanceStale):
            coord.confirm(job.job_id, rid, WORLD - 1, WORLD)
        assert coord.get(job.job_id, rid).status == STATUS_WAITING
        # The new instance confirms and only now does the roster publish.
        final = coord.confirm(job.job_id, rid, WORLD - 1, fresh)
        assert final.status == STATUS_PUBLISHED
        assert final.ranks[WORLD - 1].instance == fresh

    def test_mixed_traffic_eventually_converges(self, tmp_path):
        store, job = make_done_job(tmp_path, world=6)
        coord = CoordinationStore(store.output_root)
        rnd = coord.start_round(job)
        rid = rnd.round_id

        def hammer_confirms() -> None:
            for _ in range(50):
                for rank in range(job.world_size):
                    slot = coord.get(job.job_id, rid).ranks[rank]
                    try:
                        coord.confirm(job.job_id, rid, rank, slot.instance)
                    except CoordinationError:
                        pass  # stale/closed races are fine

        def hammer_replaces() -> None:
            for _ in range(20):
                try:
                    coord.replace(job.job_id, rid, rank=3)
                except CoordinationError:
                    pass  # publication may have closed the round

        threads = [threading.Thread(target=hammer_confirms) for _ in range(4)]
        threads += [threading.Thread(target=hammer_replaces) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        after = coord.get(job.job_id, rid)
        if after.status == STATUS_PUBLISHED:
            assert after.confirmed_ranks == job.world_size
            return
        # Otherwise drive the remaining slots home with their current instances.
        for slot in after.ranks:
            if not slot.confirmed:
                after = coord.confirm(job.job_id, rid, slot.rank, slot.instance)
        assert after.status == STATUS_PUBLISHED
        assert len({s.instance for s in after.ranks}) == job.world_size


class TestRestartPersistence:
    def test_waiting_round_survives_restart(self, tmp_path):
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        rnd = coord.start_round(job)
        coord.confirm(job.job_id, rnd.round_id, 0, 1)
        coord.confirm(job.job_id, rnd.round_id, 2, 3)
        rnd = coord.replace(job.job_id, rnd.round_id, 2)  # revoke rank 2
        new_instance = rnd.ranks[2].instance

        # Simulate a service restart: brand-new store over the same root.
        coord2 = CoordinationStore(store.output_root)
        loaded = coord2.get(job.job_id, rnd.round_id)
        assert loaded.status == STATUS_WAITING
        assert loaded.confirmed_ranks == 1
        assert loaded.waiting_ranks == [1, 2, 3]
        assert loaded.ranks[2].instance == new_instance
        assert loaded.ranks[2].retired_instances == [3]
        assert coord2.latest(job.job_id).round_id == rnd.round_id

        # The old instance still cannot confirm after restart.
        with pytest.raises(InstanceStale):
            coord2.confirm(job.job_id, rnd.round_id, 2, 3)

        # Finish the round post-restart.
        for rank, instance in ((1, 2), (2, new_instance), (3, 4)):
            loaded = coord2.confirm(job.job_id, rnd.round_id, rank, instance)
        assert loaded.status == STATUS_PUBLISHED

    def test_published_roster_survives_restart(self, tmp_path):
        store, job = make_done_job(tmp_path)
        coord = CoordinationStore(store.output_root)
        rnd = coord.start_round(job)
        for rank in range(WORLD):
            coord.confirm(job.job_id, rnd.round_id, rank, rank + 1)

        coord2 = CoordinationStore(store.output_root)
        loaded = coord2.latest(job.job_id)
        assert loaded.status == STATUS_PUBLISHED
        assert loaded.published_at is not None
        assert all(s.confirmed for s in loaded.ranks)
        assert [s.instance for s in loaded.ranks] == [1, 2, 3, 4]
        with pytest.raises(RosterPublished):
            coord2.replace(job.job_id, loaded.round_id, 0)

    def test_multiple_rounds_listed_after_restart(self, tmp_path):
        store, job = make_done_job(tmp_path, world=2)
        coord = CoordinationStore(store.output_root)
        r1 = coord.start_round(job)
        coord.confirm(job.job_id, r1.round_id, 0, 1)
        coord.confirm(job.job_id, r1.round_id, 1, 2)
        r2 = coord.start_round(job)
        coord.confirm(job.job_id, r2.round_id, 0, 1)

        coord2 = CoordinationStore(store.output_root)
        rounds = coord2.list_for(job.job_id)
        assert [r.round_id for r in rounds] == [1, 2]
        assert rounds[0].status == STATUS_PUBLISHED
        assert rounds[1].status == STATUS_WAITING
        assert rounds[1].waiting_ranks == [1]

        # Round files live next to the reshard outputs, per job directory.
        files = sorted(p.name for p in (store.output_root / job.job_id / "rounds").iterdir())
        assert files == ["round-000001.json", "round-000002.json"]
