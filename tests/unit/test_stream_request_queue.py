"""Stream requests travel on a queue, so the server's `claim` never scans (asteer row 183).

Episode `2026-12-14-stream-request-queue`. Job 25255249's heartbeat caught the server's
`claim` inside `DDict.keys()` for 1850.9 s while point operations kept working. These tests
pin the replacement's properties off Dragon; what only a Dragon runtime can show -- a native
`Queue` pickling into the task process, its `size()`, a per-thread handle on a real FLI -- is
UNVERIFIED here and read on the next GPU leg.
"""
import asyncio
import pickle
import threading

import pytest

import rome.stream as stream_mod
from rome._substrate import queue_handle
from rome.stream import (Stream, StreamConfig, StreamQueueFull, StreamStatus, StreamTask)
from rome.utils import Namespace


async def _settle(predicate, timeout=2.0, interval=0.01):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(interval)


class _NoScanDict(dict):
    """A group dictionary that refuses the operation job 25255249 measured hanging."""

    def keys(self):
        raise AssertionError("the stream scanned its group dictionary")

    def __iter__(self):
        raise AssertionError("the stream iterated its group dictionary")


def test_a_running_stream_serves_every_request_without_scanning(asyncflow):
    """Criterion 1, against a real `Stream`: no `keys()` anywhere on the request path."""
    backing = _NoScanDict()
    stream = Stream(Namespace({}, "rome|"), asyncflow)
    config = StreamConfig(name="infer", ddict=backing, batch_size=3, poll_interval=0.01,
                          process_func=lambda xs: [x * 10 for x in xs])

    async def scenario():
        await stream.start(config)
        await _settle(lambda: stream.get_status() == [StreamStatus.RUNNING])
        rids = [stream.submit(i, request_id=f"r{i}") for i in range(7)]
        got = {rid: await stream.get_output(rid, timeout=2.0, poll_interval=0.01)
               for rid in rids}
        await stream.stop()
        stream.close()
        return got

    got = asyncio.run(scenario())
    assert {rid: rec["result"] for rid, rec in got.items()} == {
        f"r{i}": i * 10 for i in range(7)}


def test_claim_is_fifo_bounded_and_publishes_what_is_left(namespace):
    """Criteria 2 and 3."""
    task = StreamTask(0, StreamConfig(name="infer", process_func=lambda xs: xs),
                      namespace.namespace("infer"), namespace)
    for i in range(5):
        task.submit(f"r{i}", i)
    assert task.pending_observed_at is None, "submitting publishes nothing"

    assert task.claim(limit=2) == [("r0", 0), ("r1", 1)]
    assert task.pending == 3
    assert task.claim(limit=10) == [("r2", 2), ("r3", 3), ("r4", 4)]
    assert task.pending == 0
    assert task.claim(limit=10) == [], "an empty queue ends the claim, never blocks"


def test_a_full_queue_refuses_by_name_within_the_put_timeout(namespace, monkeypatch):
    """Criterion 4: a server that is not claiming is a refusal, not a wait."""
    monkeypatch.setattr(stream_mod, "REQUEST_QUEUE_MAXSIZE", 2)
    monkeypatch.setattr(stream_mod, "REQUEST_PUT_TIMEOUT_S", 0.05)
    task = StreamTask(3, StreamConfig(name="infer", process_func=lambda xs: xs),
                      namespace.namespace("infer"), namespace)
    task.submit("a", 1)
    task.submit("b", 2)
    with pytest.raises(StreamQueueFull, match=r"'infer'\[3\].*not claiming"):
        task.submit("c", 3)
    assert [rid for rid, _ in task.claim(limit=10)] == ["a", "b"]


def test_the_queue_crosses_the_process_boundary_and_the_heartbeat_does_not(namespace):
    """Criterion 5, as far as it can be asked off Dragon: the task's state carries the queue
    object itself -- on Dragon a native `Queue`, whose own `__getstate__` is the cross-process
    route -- and still drops the heartbeat. Pickling a stdlib queue would ask the fixture."""
    task = StreamTask(0, StreamConfig(name="infer", process_func=lambda xs: xs),
                      namespace.namespace("infer"), namespace)
    state = task.__getstate__()
    assert state["_request_q"] is task._request_q
    assert state["heartbeat"] is None and state["task_fut"] is None


def test_concurrent_submitters_each_request_claimed_exactly_once(namespace):
    """Criterion 6: several client threads, one replica, no loss and no duplicate."""
    task = StreamTask(0, StreamConfig(name="infer", process_func=lambda xs: xs),
                      namespace.namespace("infer"), namespace)
    n_threads, per = 8, 25

    def client(t):
        for i in range(per):
            task.submit(f"t{t}-{i}", (t, i))

    threads = [threading.Thread(target=client, args=(t,)) for t in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    claimed = []
    while True:
        batch = task.claim(limit=16)
        if not batch:
            break
        claimed.extend(rid for rid, _ in batch)
    assert len(claimed) == len(set(claimed)) == n_threads * per


class _PicklableQueueLike:
    """Stands in for a Dragon `Queue`: picklable, and not a stdlib queue."""

    def __init__(self, tag="q"):
        self.tag = tag


def test_each_thread_gets_its_own_handle_on_a_dragon_style_queue():
    """Criterion 6's handle half. Off Dragon a stdlib queue is shared on purpose (it is
    thread-safe and does not pickle), so sharing cannot be observed through the stream; it is
    asked of `queue_handle` directly, with an object shaped like the one it is for."""
    q = _PicklableQueueLike()
    mine = queue_handle(q)
    assert queue_handle(q) is mine, "cached within a thread"
    assert mine is not q and pickle.dumps(mine) == pickle.dumps(q)

    other = []
    th = threading.Thread(target=lambda: other.append(queue_handle(q)))
    th.start()
    th.join()
    assert other[0] is not mine, "another thread gets its own handle"


def test_close_destroys_every_request_queue_once(namespace, asyncflow):
    """Queues are always the manager's, even when the group's dictionary was supplied."""
    stream = Stream(namespace, asyncflow)
    destroyed = []

    async def scenario():
        await stream.start(StreamConfig(name="infer", ddict={}, num_streams=2,
                                        process_func=lambda xs: xs, poll_interval=0.01))
        for t in stream.stream_tasks:
            t._request_q.destroy = (lambda i=t.index: destroyed.append(i))
        await stream.stop()
        stream.close()
        stream.close()

    asyncio.run(scenario())
    assert sorted(destroyed) == [0, 1]
