"""A stream task reports what its loop is doing, from its own process (asteer Q3b).

Job `25249809`: the `pocket_preorg` stream stopped answering at 28.4 min with zero failed reads
by its clients, and nothing in the server said where it was. These tests pin that the heartbeat
tells the two named candidates apart -- a hung `claim` (step `claim`, a growing age, a stack
inside it) from a `claim` that raised (status `FAILED`, the exception) -- and that its writer
needs neither the dictionary nor the event loop, which is the half that matters when the thing
being watched is the dictionary hanging.
"""
from __future__ import annotations

import asyncio
import json
import pickle
import threading
import time

import pytest

import rome.stream as stream_mod
from rome.stream import Stream, StreamConfig, StreamHeartbeat, StreamStatus, StreamTask


async def _settle(predicate, timeout=3.0, interval=0.01):
    for _ in range(int(timeout / interval)):
        if predicate():
            return True
        await asyncio.sleep(interval)
    return False


def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(stream_mod, "HEARTBEAT_INTERVAL_S", 0.02)
    monkeypatch.setattr(stream_mod, "HEARTBEAT_STUCK_S", 0.3)


def _upper(xs):
    """Module level, so a task carrying this config pickles."""
    return [x.upper() for x in xs]


def _config(tmp_path, **over):
    kw = dict(name="infer", process_func=_upper, batch_size=4,
              poll_interval=0.01, state_path=str(tmp_path / "hb"))
    kw.update(over)
    return StreamConfig(**kw)


def test_a_running_stream_writes_its_step_counts_and_status(namespace, asyncflow, tmp_path,
                                                            fast):
    stream = Stream(namespace, asyncflow)
    path = tmp_path / "hb.infer.0.json"

    async def scenario():
        await stream.start(_config(tmp_path))
        stream.submit_batch(["a", "b", "c"])
        await _settle(lambda: (_read(path) or {}).get("emitted") == 3)
        live = _read(path)
        await stream.stop()
        return live

    live = asyncio.run(scenario())
    assert live is not None, "no heartbeat file"
    assert live["status"] == "RUNNING" and live["emitted"] == 3 and live["claimed"] == 3
    assert live["loops"] > 0 and live["step"] in {"reload", "claim", "reap", "sleep"}
    assert live["last_emit_at"] is not None and live["failed"] is None
    final = _read(path)
    assert final["status"] == "STOPPED", "the last write is the final state"


def test_a_hung_claim_is_named_with_its_stack_once(namespace, asyncflow, tmp_path, fast,
                                                   monkeypatch):
    """The candidate where `keys()` never returns: a SYNCHRONOUS block on the loop's own thread,
    so that event loop is stuck too -- only a separate writer thread can report it. The block is
    observed and released from a third thread, which works whichever thread the test backend
    runs the stream on (including the test's own loop)."""
    release = threading.Event()
    calls = {"n": 0}
    seen: dict = {}
    real_claim = StreamTask.claim
    path = tmp_path / "hb.infer.0.json"
    stacks = tmp_path / "hb.infer.0.stack.txt"

    def claim_that_hangs_in_the_scan(self, limit=None):
        calls["n"] += 1
        if calls["n"] == 3:
            assert release.wait(10), "the test never released the claim"
        return real_claim(self, limit)

    def observer():
        end = time.monotonic() + 8
        while time.monotonic() < end and not stacks.exists():
            time.sleep(0.02)
        time.sleep(0.2)                                   # several more writes while stuck
        seen["stuck"] = _read(path)
        seen["text"] = stacks.read_text() if stacks.exists() else ""
        release.set()

    monkeypatch.setattr(StreamTask, "claim", claim_that_hangs_in_the_scan)
    stream = Stream(namespace, asyncflow)
    watcher = threading.Thread(target=observer, daemon=True)
    watcher.start()

    async def scenario():
        await stream.start(_config(tmp_path))
        await _settle(lambda: release.is_set(), timeout=10)
        await stream.stop()

    asyncio.run(scenario())
    watcher.join(10)
    stuck, text = seen.get("stuck"), seen.get("text", "")
    assert stuck is not None, "no heartbeat while the claim hung"
    assert stuck["step"] == "claim" and stuck["step_age_s"] >= 0.3, stuck
    assert stuck["stacks"] == 1, "one stack per stuck step, not one per write"
    assert text.count("=== ") == 1 and "step=claim" in text, text
    assert "claim_that_hangs_in_the_scan" in text, "the stack must reach the blocked frame"


def test_a_claim_that_raises_reads_failed_with_the_exception(namespace, asyncflow, tmp_path,
                                                             fast, monkeypatch):
    """The other candidate: `pop(key, _MISSING)` raising on an absent key ends the loop."""
    def claim_that_raises(self, limit=None):
        raise KeyError("n0001-absent")

    monkeypatch.setattr(StreamTask, "claim", claim_that_raises)
    stream = Stream(namespace, asyncflow)
    path = tmp_path / "hb.infer.0.json"

    async def scenario():
        await stream.start(_config(tmp_path))
        await _settle(lambda: (_read(path) or {}).get("failed") is not None)
        try:
            await stream.stop()
        except Exception:  # noqa: BLE001 -- the task failed; stopping it may say so
            pass

    asyncio.run(scenario())
    state = _read(path)
    assert state["status"] == "FAILED" and state["step"] == "claim", state
    assert state["failed"].startswith("KeyError") and "n0001-absent" in state["failed"], state


def test_the_writer_reads_no_dictionary(namespace, tmp_path):
    """If the dictionary is what hangs, a writer that read it would hang with it."""
    class Exploding:
        def __getattr__(self, name):
            raise AssertionError(f"the heartbeat touched the dictionary ({name})")
        def __getitem__(self, key):
            raise AssertionError("the heartbeat touched the dictionary")
        get = __getitem__

    task = StreamTask(0, _config(tmp_path), namespace.namespace("infer"), namespace)
    task.status = StreamStatus.RUNNING
    hb = StreamHeartbeat(task, str(tmp_path / "x.json"), interval=60)
    task.ddict = task.root = task._requests = task._outputs = Exploding()
    hb.step("claim")
    hb.write()
    assert _read(tmp_path / "x.json")["status"] == "RUNNING"


def test_the_heartbeat_never_crosses_a_process_boundary(namespace, tmp_path):
    """`__getstate__` drops it, and it must: it owns a thread and cannot pickle. (Off a Dragon
    node the task's own `Event`s are `threading.Event`s and do not pickle either, so pickling the
    WHOLE task here would ask the fixture, not production; the state dict is the claim.)"""
    task = StreamTask(0, _config(tmp_path), namespace.namespace("infer"), namespace)
    task.heartbeat = StreamHeartbeat(task, str(tmp_path / "x.json"), interval=60).start()
    try:
        with pytest.raises(TypeError):
            pickle.dumps(task.heartbeat)
        state = task.__getstate__()
        assert state["heartbeat"] is None and state["task_fut"] is None
        assert "heartbeat" in StreamTask._PROCESS_LOCAL
    finally:
        task.heartbeat.stop()


def test_without_a_state_path_nothing_is_written(namespace, asyncflow, tmp_path):
    stream = Stream(namespace, asyncflow)

    async def scenario():
        tasks = await stream.start(_config(tmp_path, state_path=None))
        stream.submit("a")
        await _settle(lambda: len(stream.get_outputs(consume=False)) == 1)
        await stream.stop()
        return tasks

    asyncio.run(scenario())
    assert not list(tmp_path.iterdir())
