"""HTTP-level tests for startup coordination, incl. restart via TestClient."""

from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from app.coordination import CoordinationError, CoordinationStore
from app.main import Settings, create_app
from tests.conftest import write_source

TOTAL = 1000
STEP = 321
WORLD = 4


@pytest.fixture()
def client(tmp_path):
    source = tmp_path / "src"
    write_source(
        source,
        total=TOTAL,
        step=STEP,
        weight_bounds=[0, 400, TOTAL],
        momentum_bounds=[0, 250, 800, TOTAL],
    )
    app = create_app(Settings(source_dir=source, output_root=tmp_path / "out",
                              chunk_bytes=256, sync_execution=True))
    with TestClient(app) as c:
        c.tmp_path = tmp_path
        c.source = source
        yield c


def create_done_job(client, world=WORLD) -> dict:
    resp = client.post("/reshard", json={"new_world_size": world})
    assert resp.status_code == 202, resp.text
    job = resp.json()
    assert job["status"] == "done"
    return job


def open_round(client, job_id) -> dict:
    resp = client.post(f"/jobs/{job_id}/rounds")
    assert resp.status_code == 201, resp.text
    return resp.json()


def confirm(client, job_id, round_id, rank, instance):
    return client.post(
        f"/jobs/{job_id}/rounds/{round_id}/ranks/{rank}/confirm",
        json={"instance": instance},
    )


class TestRoundLifecycle:
    def test_full_round_publishes_roster_once(self, client):
        job = create_done_job(client)
        rnd = open_round(client, job["job_id"])
        assert rnd["round_id"] == 1
        assert rnd["status"] == "waiting"
        assert [r["instance"] for r in rnd["ranks"]] == [1, 2, 3, 4]
        assert rnd["roster"] is None
        assert rnd["waiting_ranks"] == [0, 1, 2, 3]

        for rank in range(WORLD - 1):
            resp = confirm(client, job["job_id"], 1, rank, rank + 1)
            assert resp.status_code == 200
            assert resp.json()["status"] == "waiting"
            assert resp.json()["roster"] is None

        # Last confirmation publishes the roster.
        resp = confirm(client, job["job_id"], 1, WORLD - 1, WORLD)
        body = resp.json()
        assert body["status"] == "published"
        assert body["published_at"] is not None
        assert body["waiting_ranks"] == []
        roster = body["roster"]
        assert [e["rank"] for e in roster] == [0, 1, 2, 3]
        assert [e["instance"] for e in roster] == [1, 2, 3, 4]
        # Roster entries carry the shard intervals of the reshard job.
        job_ranks = {r["rank"]: r for r in job["ranks"]}
        for entry in roster:
            assert entry["start"] == job_ranks[entry["rank"]]["start"]
            assert entry["end"] == job_ranks[entry["rank"]]["end"]

        # GET keeps serving the published roster.
        got = client.get(f"/jobs/{job['job_id']}/rounds/1").json()
        assert got["status"] == "published"
        assert got["roster"] == roster

    def test_duplicate_confirmation_is_idempotent(self, client):
        job = create_done_job(client)
        open_round(client, job["job_id"])
        first = confirm(client, job["job_id"], 1, 0, 1).json()
        second = confirm(client, job["job_id"], 1, 0, 1).json()
        assert first["confirmed_ranks"] == 1
        assert second["confirmed_ranks"] == 1
        assert second["ranks"][0]["confirmed_at"] == first["ranks"][0]["confirmed_at"]

    def test_open_round_requires_done_job(self, client):
        # A world_size larger than the source is rejected outright; instead,
        # sabotage a finished job on disk like test_api does.
        job = create_done_job(client)
        store = client.app.state.store
        rank1 = store.rank_dir(job["job_id"], 1)
        (rank1 / "shard.json").unlink()
        stored = store.get(job["job_id"])
        stored.status = "failed"
        stored.ranks[1].status = "pending"
        store.save(stored)

        resp = client.post(f"/jobs/{job['job_id']}/rounds")
        assert resp.status_code == 409
        assert "done" in resp.json()["detail"]

    def test_two_active_rounds_conflict_second_round_after_publish(self, client):
        job = create_done_job(client, world=2)
        r1 = open_round(client, job["job_id"])
        resp = client.post(f"/jobs/{job['job_id']}/rounds")
        assert resp.status_code == 409
        assert "already waiting" in resp.json()["detail"]

        confirm(client, job["job_id"], r1["round_id"], 0, 1)
        confirm(client, job["job_id"], r1["round_id"], 1, 2)
        r2 = open_round(client, job["job_id"])
        assert r2["round_id"] == 2

        rounds = client.get(f"/jobs/{job['job_id']}/rounds").json()
        assert [r["round_id"] for r in rounds] == [1, 2]
        assert client.get(f"/jobs/{job['job_id']}/rounds/latest").json()["round_id"] == 2


class TestReplace:
    def test_replace_revokes_one_rank_and_old_instance_is_dead(self, client):
        job = create_done_job(client)
        open_round(client, job["job_id"])
        # Confirm ranks 0..2; leave rank 3 outstanding so the round is still
        # waiting and rank 1's process can be replaced.
        for rank in range(WORLD - 1):
            confirm(client, job["job_id"], 1, rank, rank + 1)

        resp = client.post(f"/jobs/{job['job_id']}/rounds/1/ranks/1/replace")
        assert resp.status_code == 200
        body = resp.json()
        slot = body["ranks"][1]
        new_instance = slot["instance"]
        assert new_instance == WORLD + 1
        assert slot["confirmed"] is False
        assert slot["retired_instances"] == [2]
        assert body["confirmed_ranks"] == WORLD - 2
        assert body["waiting_ranks"] == [1, 3]
        # Other ranks untouched.
        assert body["ranks"][0]["confirmed"] is True

        # Retired instance reports -> 409, state unchanged.
        stale = confirm(client, job["job_id"], 1, 1, 2)
        assert stale.status_code == 409
        assert "replaced" in stale.json()["detail"]

        # Unknown instance -> 409 as well.
        unknown = confirm(client, job["job_id"], 1, 1, 999)
        assert unknown.status_code == 409

        # New instance confirms -> then the last outstanding rank 3 confirms
        # and the roster publishes, carrying the new instance.
        waiting = confirm(client, job["job_id"], 1, 1, new_instance).json()
        assert waiting["status"] == "waiting"
        done = confirm(client, job["job_id"], 1, 3, 4).json()
        assert done["status"] == "published"
        assert done["roster"][1]["instance"] == new_instance

    def test_replace_after_publish_rejected(self, client):
        job = create_done_job(client, world=2)
        open_round(client, job["job_id"])
        confirm(client, job["job_id"], 1, 0, 1)
        confirm(client, job["job_id"], 1, 1, 2)
        resp = client.post(f"/jobs/{job['job_id']}/rounds/1/ranks/0/replace")
        assert resp.status_code == 409
        assert "already published" in resp.json()["detail"]

    def test_rank_out_of_range_404(self, client):
        job = create_done_job(client, world=2)
        open_round(client, job["job_id"])
        resp = client.post(f"/jobs/{job['job_id']}/rounds/1/ranks/7/replace")
        assert resp.status_code == 404
        resp = confirm(client, job["job_id"], 1, 7, 1)
        assert resp.status_code == 404


class TestConcurrentRaceOverHttp:
    def test_confirm_and_replace_on_last_rank(self, client):
        """Race the final confirmation against a replacement.

        Driven through the same CoordinationStore the HTTP endpoints use
        (TestClient calls are synchronous, so real threads hit the store
        directly): every iteration must end either published or waiting —
        never a torn state.
        """
        job = create_done_job(client, world=3)
        coord: CoordinationStore = client.app.state.coord
        stored_job = client.app.state.store.get(job["job_id"])

        # Ranks 0 and 1 are already confirmed; rank 2 (instance 3) holds the
        # last outstanding confirmation. Under the GIL one ordering tends to
        # dominate, so the loop asserts only that every iteration lands in one
        # of the two legal states; both branches are pinned deterministically
        # elsewhere (test_coordination_api::TestReplace / test_coordination).
        outcomes = {"published": 0, "replaced": 0}
        for _ in range(100):
            rnd = coord.start_round(stored_job)
            rid = rnd.round_id
            coord.confirm(job["job_id"], rid, 0, 1)
            coord.confirm(job["job_id"], rid, 1, 2)
            barrier = threading.Barrier(2)
            results: list[Exception | None] = []

            def c() -> None:
                try:
                    barrier.wait()
                    coord.confirm(job["job_id"], rid, 2, 3)
                    results.append(None)
                except CoordinationError as exc:
                    results.append(exc)
                except threading.BrokenBarrierError:
                    pass

            def r() -> None:
                try:
                    barrier.wait()
                    coord.replace(job["job_id"], rid, 2)
                    results.append(None)
                except CoordinationError as exc:
                    results.append(exc)
                except threading.BrokenBarrierError:
                    pass

            t1, t2 = threading.Thread(target=c), threading.Thread(target=r)
            t1.start(); t2.start(); t1.join(); t2.join()

            after = coord.get(job["job_id"], rid)
            if after.status == "published":
                outcomes["published"] += 1
                assert any(isinstance(e, Exception) for e in results)
                assert after.ranks[2].instance == 3
                assert after.ranks[2].confirmed is True
            else:
                outcomes["replaced"] += 1
                assert after.ranks[2].confirmed is False
                assert after.ranks[2].instance != 3
                assert 3 in after.ranks[2].retired_instances
                # New instance can still finish it.
                assert coord.confirm(
                    job["job_id"], rid, 2, after.ranks[2].instance
                ).status == "published"

        assert sum(outcomes.values()) == 100


class TestRestart:
    def test_round_state_queryable_after_service_restart(self, client, tmp_path):
        job = create_done_job(client, world=3)
        open_round(client, job["job_id"])
        confirm(client, job["job_id"], 1, 0, 1)
        replaced = client.post(
            f"/jobs/{job['job_id']}/rounds/1/ranks/2/replace"
        ).json()
        new_instance = replaced["ranks"][2]["instance"]

        # Restart: a fresh app/store instance on the same output root.
        app2 = create_app(Settings(source_dir=client.source,
                                   output_root=tmp_path / "out",
                                   chunk_bytes=256, sync_execution=True))
        with TestClient(app2) as client2:
            latest = client2.get(f"/jobs/{job['job_id']}/rounds/latest").json()
            assert latest["round_id"] == 1
            assert latest["status"] == "waiting"
            assert latest["waiting_ranks"] == [1, 2]
            assert latest["ranks"][2]["instance"] == new_instance
            assert latest["ranks"][2]["retired_instances"] == [3]

            # Retired instance remains dead after restart.
            stale = confirm(client2, job["job_id"], 1, 2, 3)
            assert stale.status_code == 409

            confirm(client2, job["job_id"], 1, 1, 2)
            done = confirm(client2, job["job_id"], 1, 2, new_instance).json()
            assert done["status"] == "published"

        # Another restart: the published roster is still queryable.
        app3 = create_app(Settings(source_dir=client.source,
                                   output_root=tmp_path / "out",
                                   chunk_bytes=256, sync_execution=True))
        with TestClient(app3) as client3:
            got = client3.get(f"/jobs/{job['job_id']}/rounds/1").json()
            assert got["status"] == "published"
            assert [e["instance"] for e in got["roster"]] == [1, 2, new_instance]
            resp = client3.post(f"/jobs/{job['job_id']}/rounds/1/ranks/0/replace")
            assert resp.status_code == 409

    def test_unknown_round_404(self, client):
        job = create_done_job(client, world=2)
        assert client.get(f"/jobs/{job['job_id']}/rounds/latest").status_code == 404
        assert client.get(f"/jobs/{job['job_id']}/rounds/5").status_code == 404
