"""Stream Manager — persistent asynchronous inference and reward streams.

Inference and reward are not one-shot calls in ROME; they are long-lived
tasks that sit on their nodes and keep processing requests for the whole
campaign. The stream manager owns them: it submits them to asyncflow as
services, feeds them requests from anywhere in the host workflow, collects
their outputs, and — the part that closes ROME's loop — hot-swaps their weights
whenever the training manager publishes a newer checkpoint.

The workflow supplies the actual inference and reward code. ROME supplies the
loop around it::

    await rome.stream.start(StreamConfig(
        name="generate",
        kind=StreamKind.INFERENCE,
        load_func=lambda path, ctx: load_my_model(path),
        process_func=lambda prompts, ctx: ctx.model.generate(prompts),
        num_streams=4,
        num_gpus=1,
    ))

A workflow that would rather own its own loop passes ``stream_func`` instead
and gets the same context object, including the reload signal.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import queue as _stdqueue
import socket
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from rome._substrate import (DDict, Event, allocate_queue, allocate_store, queue_depth,
                              queue_handle)

from rome._logging import get_logger
from rome.utils import (
    MODEL_PATH_KEY,
    MODEL_VERSION_KEY,
    Namespace,
    _MISSING,
    resource_description,
    submit_task,
)

log = get_logger(__name__)

REQUEST_NS = "req"
"""**Retired for requests, 2026-12-14** (asteer row 183, episode
``2026-12-14-stream-request-queue``): requests now travel on each replica's own queue,
:data:`REQUEST_QUEUE_MAXSIZE`. Kept as a name so nothing else silently reuses the prefix."""

REQUEST_QUEUE_MAXSIZE = 256
"""Capacity of each replica's request queue.

**Sized from what has been observed, with room**: at most ``LOCAL_WORKERS = 4`` scoring
adapters run at once campaign-wide (asteer row 198), so at most four requests are in flight
from live clients, and the most ever left behind by refused clients in one hour is 15 (job
``25255249``, whose server stopped claiming at 29.4 min). 256 is 64x the first and 17x the
second. Dragon's own default is 100."""

REQUEST_PUT_TIMEOUT_S = 10.0
"""How long :meth:`StreamTask.submit` waits for room before refusing. A full queue means the
server is not claiming, and a client that waited longer would only spend more of its 110 s
budget learning the same thing."""


class StreamQueueFull(RuntimeError):
    """A replica's request queue had no room within :data:`REQUEST_PUT_TIMEOUT_S`."""
OUTPUT_NS = "out"
"""Sub-namespace holding one key per finished result."""
STATUS_NS = "status"
"""Sub-namespace holding one key per replica's status."""
PENDING_NS = "pending"
"""Sub-namespace holding one key per replica's last observed queue depth.

**Written by the task, read by the driver, and that direction is the whole point**
(asteer item 166). The depth used to be computed where it was read --
``len(self._requests.keys())`` -- which made the *driver* scan a sub-namespace the
*task* pops from. Two things were wrong with that and only one of them was the hang.

A Dragon ``DDict.keys()`` scan **silently returns a truncated list** when another
client pops concurrently (``rome/data.py`` says so in a warning, with a measured
scan that returned 39 of 400 keys and reported success), and ``claim`` is exactly
such a popper -- so the number could be short without saying so. And on
2026-12-07 that scan stopped returning at all, inside the campaign driver's event
loop, taking the whole campaign's logging and reaping with it for the rest of a
one-hour allocation (job 25077309; 32 consecutive ``faulthandler`` dumps in the
same frame). **Why it never returned is NOT established** and nothing here claims
it: this moves the count to the one process whose scan cannot race itself.
"""

#: Seconds any ONE dictionary operation on a stream group may take before it raises.
#:
#: **Dragon's own default is `None`, which is unbounded** (`DDICT_DEFAULT_TIMEOUT`,
#: `dragon/data/ddict/ddict.py:84`), and that is what this exists to stop shipping.
#: There is no per-call and no settable timeout -- `DDict.timeout` is a read-only
#: property -- so construction is the only place it can be done.
DEFAULT_STREAM_DDICT_TIMEOUT_S = 30.0

DEFAULT_STREAM_DDICT_KWARGS: Dict[str, Any] = {
    "managers_per_node": 1,
    "n_nodes": 1,
    "total_mem": 256 * 1024 ** 2,
    "timeout": DEFAULT_STREAM_DDICT_TIMEOUT_S,
}
"""Defaults for a stream group's DDict.

Much smaller than the manager's, because a group only ever holds requests in
flight and results not yet collected -- it does not accumulate. Override per
group via :attr:`StreamConfig.ddict_kwargs`.

**`timeout` IS BOUNDED, AND A STACK IS WHY** (asteer item 183, job 25166319,
2026-12-10 -- the first stack captured in four jobs that ended in a dead window).
Three threads were blocked inside this dictionary at the same moment, in three
DIFFERENT kinds of operation:

* a **scan** -- ``_keys`` <- ``Namespace.drain`` <- :meth:`Stream.get_outputs`, a
  design task reading its answer;
* a **write** -- ``_put`` <- ``Namespace.__setitem__`` <- :meth:`StreamTask.submit`,
  another design task writing its request;
* a **point get** -- ``_recv_dmsg_and_val`` <- ``Namespace.get`` <-
  :meth:`StreamTask.pending_observed_at`, the depth diagnostic.

~~So no call pattern is pathological and de-scanning fixes nothing: the dictionary
had stopped serving.~~ **REFUTED by job `25179321` (asteer row 198, 2026-12-11)**: Dragon's
client logged 590 successful point gets, a flat 6 a minute straight through that job's
22-minute dead window. Point gets kept working; the scan, which must hear from every
manager, is what did not return. So the design client no longer scans at all: it pops its
own answer by key (:meth:`Stream.pop_output`), and the task reaps what nobody collected
(:attr:`StreamConfig.output_ttl`). The design client sat **743 s** against its own 110 s wait,
because that wait is checked BETWEEN polls while the poll itself was unbounded --
see `SurrogateStreamClient.score` in the smb example. **Why it stops serving is
still unattributed** (item 166 closed without attributing why ``_keys`` never
returned); this bounds the symptom so the caller gets an exception it can report
instead of a hang nothing can see.

**The manager's dictionary is deliberately NOT bounded**
(:data:`rome.manager.DEFAULT_DDICT_KWARGS`): it is a different allocation, none of
the three blocked threads touched it, and a corpus is meant to grow. Item 166
declined a blanket bound for that reason and was right to.

**Keep it well under the caller's own wait.** A stream operation is a put or get on
256 MiB holding only requests in flight; its normal latency is far under a second,
while a caller's wait covers the whole round trip including the model computing. A
bound above that wait leaves the caller's deadline unreachable, which is the defect
this is here to close.
"""


class StreamStatus(Enum):
    """Status of a single inference/reward stream task."""

    NOT_STARTED = 0
    STARTING = 1
    RUNNING = 2
    RELOADING = 3
    STOPPING = 4
    STOPPED = 5
    FAILED = 6


class StreamKind(str, Enum):
    """What a stream is for.

    Both kinds run the same loop; the distinction is for routing and reporting.
    It matters because reward streams are the ones whose outputs feed the data
    manager.
    """

    INFERENCE = "inference"
    REWARD = "reward"


@dataclass
class StreamConfig:
    """Configuration for a group of identical stream tasks.

    Parameters
    ----------
    name : str
        Identifies the stream group. Requests are routed by name, so a workflow
        can run several independent groups side by side.
    kind : StreamKind
        ``INFERENCE`` or ``REWARD``.
    process_func : Callable
        The workflow's per-batch work: ``(inputs, ctx) -> results``, where
        ``inputs`` is a list of payloads and ``results`` is a list of the same
        length. May be sync or async. A plain ``(inputs)`` function is accepted
        too, so existing code needs no signature change.
    load_func : Optional[Callable]
        ``(model_path, ctx) -> model``, called at startup and on every reload.
        The result becomes ``ctx.model``. Omit for streams that need no model
        (most reward functions).
    stream_func : Optional[Callable]
        Full override: ``(ctx) -> None``, replacing the managed loop. The
        implementation must honour ``ctx.should_stop()`` and call
        ``ctx.maybe_reload()`` between batches. ``process_func`` is ignored.
    model_path : Optional[str]
        Initial checkpoint. When ``None`` the stream starts from whatever the
        training manager has already published, if anything.
    num_streams : int
        How many identical tasks to run for this group.
    num_gpus, num_nodes : int
        Per-task resources, turned into an asyncflow ``task_description``.
    task_description : Optional[dict]
        Backend-specific resource request, passed through to asyncflow
        verbatim. Overrides ``num_gpus``/``num_nodes`` when set.
    as_service : bool
        Submit as an asyncflow service task (default). Streams outlive
        individual workflow stages, which is exactly what services are for.
    batch_size : int
        Maximum requests handed to ``process_func`` in one call.
    poll_interval : float
        Seconds to idle when the request queue is empty.
    auto_reload : bool
        Watch the published model version and reload without being asked —
        "the model is reloaded when the Stream Manager sees that a new model
        checkpoint is available". Turn off to reload only on an explicit
        :meth:`Stream.reload_model`.
    drain_on_stop : bool
        Finish already-queued requests before stopping.
    on_output : Optional[Callable[[dict], None]]
        Called with each output record as it is produced. The manager uses this
        to pipe reward-stream results into the data manager.
    load_kwargs : dict
        Extra keyword arguments for ``load_func``.
    ddict : DDict, optional
        Dictionary backing this group's request and result queues. When
        ``None`` the stream manager allocates one and destroys it on stop.
    ddict_kwargs : dict, optional
        Passed to ``DDict(...)`` when the manager allocates the group's
        dictionary. Defaults to :data:`DEFAULT_STREAM_DDICT_KWARGS`.
    state_path : str, optional
        Prefix of a per-task heartbeat file the task's own process writes
        (:class:`StreamHeartbeat`): ``<state_path>.<name>.<index>.json``, the
        loop's current step and its age, plus the loop thread's stack once a
        step has been stuck for :data:`HEARTBEAT_STUCK_S`. Carried in the
        pickled config, not the environment, because the task runs in a
        process the driver does not start. ``None`` writes nothing.
    output_ttl : float, optional
        Seconds after which this task pops, by key, an output record it wrote
        that nobody has collected. ``None`` (the default) never reaps, which is
        right for a consumer that drains with :meth:`Stream.get_outputs`: the
        drain sweeps everything. A consumer that pops by key
        (:meth:`Stream.pop_output` / :meth:`Stream.get_output`) leaves behind
        the record of any client that gave up, so it sets this well above its
        own wait. **No scan is involved**: the task is the namespace's only
        writer, so it remembers what it wrote (asteer row 166's principle).
    """

    name: str = "default"
    kind: StreamKind = StreamKind.INFERENCE
    process_func: Optional[Callable] = None
    load_func: Optional[Callable] = None
    stream_func: Optional[Callable] = None
    model_path: Optional[str] = None
    num_streams: int = 1
    num_gpus: int = 1
    num_nodes: int = 1
    task_description: Optional[Dict[str, Any]] = None
    as_service: bool = True
    batch_size: int = 1
    poll_interval: float = 0.1
    auto_reload: bool = True
    drain_on_stop: bool = True
    on_output: Optional[Callable[[Dict[str, Any]], None]] = None
    load_kwargs: Dict[str, Any] = field(default_factory=dict)
    ddict: Any = None
    ddict_kwargs: Optional[Dict[str, Any]] = None
    output_ttl: Optional[float] = None
    state_path: Optional[str] = None

    def validate(self) -> None:
        if self.stream_func is None and self.process_func is None:
            raise ValueError(
                "StreamConfig needs either process_func (managed loop) or "
                "stream_func (self-driven loop)"
            )
        if self.num_streams < 1:
            raise ValueError("StreamConfig.num_streams must be >= 1")
        if self.output_ttl is not None and not self.output_ttl > 0:
            raise ValueError("StreamConfig.output_ttl must be positive, or None to never reap")

    def describe_resources(self) -> Dict[str, Any]:
        if self.task_description is not None:
            return self.task_description
        return resource_description(gpus=self.num_gpus, nodes=self.num_nodes)


class StreamContext:
    """Handle given to workflow code running inside a stream task.

    Exposes the loaded model, the reload/stop signals and the shared DDict, so
    a self-driven ``stream_func`` has everything the managed loop has.
    """

    def __init__(self, task: "StreamTask"):
        self._task = task
        self.model: Any = None

    @property
    def config(self) -> StreamConfig:
        return self._task.config

    @property
    def index(self) -> int:
        """Which replica of the group this is (``0..num_streams-1``)."""
        return self._task.index

    @property
    def ddict(self) -> Namespace:
        """ROME's shared state — the same view the managers use."""
        return self._task.root

    @property
    def stream_ddict(self) -> Namespace:
        """This stream group's own slice of the shared state."""
        return self._task.ddict

    @property
    def model_path(self) -> Optional[str]:
        return self._task.model_path

    @property
    def model_version(self) -> int:
        return self._task.local_version

    def should_stop(self) -> bool:
        return self._task.stop_event.is_set()

    def maybe_reload(self) -> bool:
        """Reload weights if a newer checkpoint is available; returns whether it did."""
        return self._task.maybe_reload(self)

    def next_requests(self, limit: Optional[int] = None) -> List[Tuple[str, Any]]:
        """Claim up to ``limit`` pending requests as ``(request_id, payload)``."""
        return self._task.claim(limit)

    def emit(self, request_id: str, result: Any) -> Dict[str, Any]:
        """Publish one result back to the workflow."""
        return self._task.emit(request_id, result)


class StreamTask:
    """One persistent inference or reward stream task.

    Holds the asyncflow future for the running task plus its control signals.
    Status lives in the DDict rather than on the object, so a manager on
    another node can read it.
    """

    def __init__(self, index: int, config: StreamConfig, ddict: Namespace,
                 root: Namespace, task_fut: Any = None):
        self.index = index
        self.config = config
        self.ddict = ddict
        """This stream group's slice of the DDict (requests, results, status)."""
        self.root = root
        """ROME's root namespace, where the published checkpoint lives."""
        self.task_fut = task_fut
        self.reload_event = Event()
        self.stop_event = Event()
        self.local_version = 0
        self.model_path: Optional[str] = config.model_path
        #: This replica's request queue (asteer row 183): created HERE, in the driver, so it
        #: exists before the task body is pickled into its process, where it arrives as a
        #: Dragon ``Queue``'s own picklable state. Outputs stay in the dictionary, by key.
        self._request_q = allocate_queue(REQUEST_QUEUE_MAXSIZE)
        self._request_q_closed = False
        self._outputs = ddict.namespace(OUTPUT_NS)
        self._status_key = f"{STATUS_NS}|{index}"
        self._pending_key = f"{PENDING_NS}|{index}"
        #: request_id -> monotonic time this task wrote its output, oldest first. Kept
        #: only when ``config.output_ttl`` is set; local to the task's own process.
        self._emitted: "OrderedDict[str, float]" = OrderedDict()
        #: Orphans this task has popped, for the record (asteer row 198, criterion 5).
        self.reaped = 0
        #: This process's :class:`StreamHeartbeat`, or ``None``; set by
        #: :func:`run_stream_task` inside the task's process, never pickled.
        self.heartbeat: Optional["StreamHeartbeat"] = None
        self.status = StreamStatus.NOT_STARTED

    # -- crossing a process boundary ----------------------------------------

    #: Attributes that belong to the *driver* and must never be pickled into a
    #: task process. ``task_fut`` is the killer: the task body closes over this
    #: object by reference, and a multi-process backend pickles that body from
    #: its dispatcher thread *after* :meth:`StreamManager.start` has assigned
    #: the submission future here. An ``_asyncio.Future`` cannot be pickled, so
    #: the dispatcher raises, dies, and every task queued behind it -- ROME's
    #: or the host workflow's -- silently never runs. Dropping it here makes the
    #: body picklable whenever the backend gets round to it.
    _DRIVER_ONLY = ("task_fut",)

    #: Attributes local to whichever process holds them: the heartbeat owns a
    #: thread, which does not pickle and would mean nothing in another process.
    _PROCESS_LOCAL = ("heartbeat",)

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        for name in self._DRIVER_ONLY + self._PROCESS_LOCAL:
            state[name] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)

    # -- status -------------------------------------------------------------

    @property
    def status(self) -> StreamStatus:
        value = self.ddict.get(self._status_key, StreamStatus.NOT_STARTED.name)
        if isinstance(value, StreamStatus):
            return value
        try:
            return StreamStatus[value]
        except KeyError:  # pragma: no cover - defensive
            return StreamStatus.NOT_STARTED

    @status.setter
    def status(self, value: StreamStatus) -> None:
        # A process-local copy FIRST, so the heartbeat's writer can report the
        # status without a dictionary read -- and still has it if this write hangs.
        self._status_local = value
        # Stored by name: enum members do not survive every serializer, names do.
        self.ddict[self._status_key] = value.name

    # -- queues -------------------------------------------------------------

    @property
    def pending(self) -> int:
        """Queue depth as the task last observed it -- **one key read, never a scan**.

        ``0`` both when the queue is empty and when the task has not claimed yet;
        :attr:`pending_observed_at` is what tells those apart, and a caller that
        cares must look at it. See :data:`PENDING_NS` for why this is not counted
        here any more (asteer item 166).
        """
        record = self.ddict.get(self._pending_key)
        if not isinstance(record, dict):
            return 0
        try:
            return max(0, int(record.get("depth", 0)))
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return 0

    @property
    def pending_observed_at(self) -> Optional[float]:
        """When the task last published :attr:`pending`, or ``None`` if it never has.

        **A stale number that looks live is worse than no number**, which is why the
        depth carries its own timestamp rather than being reported bare.
        """
        record = self.ddict.get(self._pending_key)
        if not isinstance(record, dict):
            return None
        try:
            return float(record["at"])
        except (KeyError, TypeError, ValueError):  # pragma: no cover - defensive
            return None

    def publish_pending(self, depth: int) -> None:
        """Record the queue depth this task just observed. Task-side only."""
        self.ddict[self._pending_key] = {"depth": max(0, int(depth)),
                                         "at": time.time()}

    def submit(self, request_id: str, payload: Any) -> None:
        """Put one request on this replica's queue, or refuse within the put timeout.

        A full queue raises :class:`StreamQueueFull` naming the stream and replica rather than
        waiting: it means the server is not claiming, and the scoring client turns any
        transport failure into ``StreamUnavailable``.
        """
        try:
            queue_handle(self._request_q).put((request_id, payload),
                                              timeout=REQUEST_PUT_TIMEOUT_S)
        except _stdqueue.Full:
            raise StreamQueueFull(
                f"stream {self.config.name!r}[{self.index}] request queue is full "
                f"({REQUEST_QUEUE_MAXSIZE}) after {REQUEST_PUT_TIMEOUT_S:.0f}s: the server "
                f"is not claiming"
            ) from None

    def claim(self, limit: Optional[int] = None) -> List[Tuple[str, Any]]:
        """Take up to ``limit`` requests off this replica's queue, and publish what is left.

        **No scan, by construction** (asteer row 183, episode
        ``2026-12-14-stream-request-queue``). This used to list every key of a request
        namespace and pop each -- and job ``25255249``'s heartbeat caught that ``keys()``
        not returning for **1850.9 s**, inside Dragon's ``ddict._keys``, while point
        operations kept working. A queue's ``get`` is exclusive, so a request is still owned
        by exactly one claimer, and ``get_nowait`` never blocks: an empty queue ends the
        claim and the loop sleeps its ``poll_interval`` as before.

        The depth published afterwards is the queue's own count, which Dragon documents as
        approximate; it keeps its timestamp (:data:`PENDING_NS`, asteer item 166).
        """
        limit = limit or self.config.batch_size
        q = queue_handle(self._request_q)
        out: List[Tuple[str, Any]] = []
        while len(out) < limit:
            try:
                request_id, payload = q.get_nowait()
            except _stdqueue.Empty:
                break
            out.append((request_id, payload))
        self.publish_pending(queue_depth(q))
        return out

    def close_request_queue(self) -> None:
        """Destroy this replica's request queue, if the substrate has a destroy. Idempotent."""
        if self._request_q_closed:
            return
        self._request_q_closed = True
        destroy = getattr(self._request_q, "destroy", None)
        if destroy is None:
            return
        try:
            destroy()
        except Exception:  # noqa: BLE001 - teardown must not mask a real error
            traceback.print_exc()

    def emit(self, request_id: str, result: Any) -> Dict[str, Any]:
        record = {
            "request_id": request_id,
            "result": result,
            "stream": self.config.name,
            "stream_index": self.index,
            "kind": self.config.kind.value,
            "model_version": self.local_version,
            "completed_at": time.time(),
        }
        self._outputs[request_id] = record
        if self.config.output_ttl is not None:
            self._emitted[request_id] = time.monotonic()
            self.reap_outputs()
        if self.config.on_output is not None:
            try:
                self.config.on_output(record)
            except Exception:  # noqa: BLE001 - a bad hook must not kill the stream
                traceback.print_exc()
        return record

    def reap_outputs(self, now: Optional[float] = None) -> int:
        """Pop, by key, every output this task wrote more than ``output_ttl`` ago.

        Returns how many were still there -- orphans, whose client gave up. A
        record its client already collected pops as absent and counts nothing.
        Called on each emit and while idle, so no thread or timer is added.
        """
        ttl = self.config.output_ttl
        if ttl is None or not self._emitted:
            return 0
        cutoff = (time.monotonic() if now is None else now) - ttl
        found = 0
        while self._emitted:
            rid, at = next(iter(self._emitted.items()))
            if at > cutoff:
                break
            del self._emitted[rid]
            # `None`, not `_MISSING`: `Namespace.pop` reads `_MISSING` as "no default" and
            # raises on an absent key. Output records are always dicts.
            if self._outputs.pop(rid, None) is not None:
                found += 1
        if found:
            self.reaped += found
            log.info("%s[%d] reaped %d orphaned output%s older than %.0fs (%d in all)",
                     self.config.name, self.index, found, "" if found == 1 else "s", ttl,
                     self.reaped)
        return found

    # -- weights ------------------------------------------------------------

    def published_version(self) -> int:
        return int(self.root.get(MODEL_VERSION_KEY, 0))

    def needs_reload(self) -> bool:
        if self.reload_event.is_set():
            return True
        if not self.config.auto_reload:
            return False
        return self.published_version() > self.local_version

    def maybe_reload(self, ctx: "StreamContext") -> bool:
        """Load the newest published checkpoint into this task, if there is one."""
        if not self.needs_reload():
            return False
        path = self.root.get(MODEL_PATH_KEY) or self.model_path
        version = self.published_version()
        self.status = StreamStatus.RELOADING
        try:
            if self.config.load_func is not None and path is not None:
                ctx.model = _call_user(
                    self.config.load_func, path, ctx, **self.config.load_kwargs
                )
            self.model_path = path
            self.local_version = max(version, self.local_version)
            log.info("%s[%d] reloaded weights -> v%d (%s)",
                     self.config.name, self.index, self.local_version,
                     os.path.basename(path) if path else "no checkpoint")
            # Cleared last, so a waiter in reload_model() only unblocks once the
            # new weights are actually in memory.
            self.reload_event.clear()
            self.status = StreamStatus.RUNNING
            return True
        except Exception:
            # Leave status=FAILED so waiters in reload_model() don't incorrectly
            # assume the reload succeeded.
            self.status = StreamStatus.FAILED
            self.reload_event.clear()
            raise

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"<StreamTask {self.config.name}[{self.index}] "
            f"status={self.status.name} v={self.local_version}>"
        )


class Stream:
    """Stream manager: owns every inference and reward stream in a run.

    Each stream group gets **its own DDict** for requests and results, rather
    than sharing the manager's. A dictionary has no server-side prefix query, so
    a scan lists every key in it and filters client-side; sharing one dictionary
    would make the cost of a replica's poll grow with the corpus, coupling two
    rates that have nothing to do with each other. Per group, a scan covers only
    that group's in-flight work, which does not accumulate.

    The manager's own dictionary is still used, read-only from here, for the
    published checkpoint — that is what the streams reload from.

    Parameters
    ----------
    ddict : Namespace
        ROME's shared state, holding the published checkpoint.
    asyncflow : WorkflowEngine
        Engine the stream tasks are submitted to, as services.
    """

    def __init__(self, ddict: Namespace, asyncflow: Any):
        self.ddict = ddict
        self.asyncflow = asyncflow
        self.stream_tasks: List[StreamTask] = []
        self._configs: Dict[str, StreamConfig] = {}
        self._round_robin: Dict[str, int] = {}
        #: group name -> Namespace over that group's dictionary.
        self._group_ns: Dict[str, Namespace] = {}
        #: Groups whose dictionary this manager allocated, and must destroy.
        self._owned: Dict[str, Any] = {}

    # -- lifecycle ----------------------------------------------------------

    async def start(self, config: StreamConfig) -> List[StreamTask]:
        """Start ``config.num_streams`` persistent tasks for one stream group.

        Call it once per group — typically an inference group and a reward
        group — against the same manager.
        """
        config.validate()
        self._configs[config.name] = config
        self._round_robin.setdefault(config.name, 0)
        ns = self._open_group(config)
        description = config.describe_resources()

        started: List[StreamTask] = []
        for i in range(config.num_streams):
            task = StreamTask(index=i, config=config, ddict=ns, root=self.ddict)
            task.status = StreamStatus.STARTING

            # Captures the StreamTask and nothing else. A Dragon execution
            # backend runs a task body in a *different process*, so the entry
            # point has to pickle; capturing ``self`` would drag the workflow
            # engine along, which does not pickle -- and the submission then
            # hangs rather than raising. See docs/delta.md.
            async def stream_entry(_task=task):
                await run_stream_task(_task)

            stream_entry.__name__ = f"rome_stream_{config.name}_{i}"
            task.task_fut = submit_task(
                self.asyncflow,
                stream_entry,
                task_description=description,
                service=config.as_service,
            )
            self.stream_tasks.append(task)
            started.append(task)
        log.info("started %s stream '%s' (%d replica%s, %d gpu%s each)",
                 config.kind.value, config.name, config.num_streams,
                 "" if config.num_streams == 1 else "s", config.num_gpus,
                 "" if config.num_gpus == 1 else "s")
        return started

    def _open_group(self, config: StreamConfig) -> Namespace:
        """Get (or allocate) the dictionary backing one stream group."""
        existing = self._group_ns.get(config.name)
        if existing is not None:
            return existing
        if config.ddict is not None:
            group_ddict = config.ddict
        else:
            group_ddict = allocate_store(
                **{**DEFAULT_STREAM_DDICT_KWARGS, **(config.ddict_kwargs or {})}
            )
            self._owned[config.name] = group_ddict
        # No key prefix: the dictionary is dedicated to this group, so its
        # sub-namespaces (req/out/status) are the only things in it.
        ns = Namespace(group_ddict, "")
        self._group_ns[config.name] = ns
        return ns

    def _namespace(self, name: str) -> Namespace:
        """The namespace for a started group."""
        try:
            return self._group_ns[name]
        except KeyError:
            raise RuntimeError(f"stream {name!r} has not been started") from None

    # -- request/response ---------------------------------------------------

    def submit(self, payload: Any, stream: Optional[str] = None,
               request_id: Optional[str] = None) -> str:
        """Queue one request and return its id.

        Requests round-robin across the group's replicas, so every task gets an
        even share without needing a shared claim protocol.
        """
        name = self._resolve_name(stream)
        tasks = self.tasks_for(name)
        if not tasks:
            raise RuntimeError(f"stream {name!r} has not been started")
        rid = request_id or uuid.uuid4().hex
        index = self._round_robin[name] % len(tasks)
        self._round_robin[name] = index + 1
        tasks[index].submit(rid, payload)
        return rid

    def submit_batch(self, payloads: List[Any], stream: Optional[str] = None) -> List[str]:
        """Queue many requests; returns their ids in order."""
        return [self.submit(p, stream=stream) for p in payloads]

    def get_outputs(self, stream: Optional[str] = None,
                    consume: bool = True) -> List[Dict[str, Any]]:
        """Collect finished results, oldest first.

        Parameters
        ----------
        stream : str, optional
            Which group to read. Defaults to the only started group.
        consume : bool
            Remove results as they are read (default). Pass ``False`` to peek
            without draining — useful for progress displays.
        """
        ns = self._namespace(self._resolve_name(stream)).namespace(OUTPUT_NS)
        pairs = ns.drain() if consume else ns.items()
        records = [v for _, v in pairs if isinstance(v, dict)]
        records.sort(key=lambda r: r.get("completed_at", 0.0))
        return records

    def pop_output(self, request_id: str,
                   stream: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """One request's result if it has arrived, else ``None``. Never waits.

        **A single point pop: no** ``keys()`` **scan, no fan-out to every manager,
        and no race with another client** -- each caller removes only its own
        key. The synchronous half of :meth:`get_output`, for a caller that
        polls on a thread of its own.
        """
        ns = self._namespace(self._resolve_name(stream)).namespace(OUTPUT_NS)
        record = ns.pop(request_id, None)
        return record if isinstance(record, dict) else None

    async def get_output(self, request_id: str, stream: Optional[str] = None,
                         timeout: Optional[float] = None,
                         poll_interval: float = 0.05) -> Optional[Dict[str, Any]]:
        """Await one specific request's result.

        Returns ``None`` on timeout rather than raising, so a caller polling
        several requests can keep going.
        """
        deadline = None if timeout is None else time.time() + timeout
        while True:
            record = self.pop_output(request_id, stream)
            if record is not None:
                return record
            if deadline is not None and time.time() >= deadline:
                return None
            await asyncio.sleep(poll_interval)

    def pending(self, stream: Optional[str] = None) -> int:
        """How many requests are queued and not yet claimed."""
        return sum(t.pending for t in self.tasks_for(self._resolve_name(stream)))

    # -- weights ------------------------------------------------------------

    def signal_reload(self, model_path: Optional[str] = None,
                      stream: Optional[str] = None) -> List[StreamTask]:
        """Raise the reload flag on the targeted tasks without waiting.

        Each task swaps weights between batches on its own schedule, so this
        never interrupts an in-flight inference call.
        """
        if model_path is not None:
            self.ddict[MODEL_PATH_KEY] = model_path
        targets = self.stream_tasks if stream is None else self.tasks_for(stream)
        for task in targets:
            if model_path is not None:
                task.config.model_path = model_path
            task.reload_event.set()
        return targets

    async def reload_model(self, model_path: Optional[str] = None,
                           stream: Optional[str] = None,
                           wait_for_reload: bool = True,
                           timeout: float = 300.0) -> None:
        """Tell the streams to pick up new weights.

        Called explicitly by the workflow, or implicitly by :meth:`on_checkpoint`
        when the training manager publishes. ``model_path=None`` means "reload
        whatever is currently published".
        """
        targets = self.signal_reload(model_path, stream)
        if not wait_for_reload:
            return
        deadline = time.time() + timeout
        for task in targets:
            while task.reload_event.is_set() and time.time() < deadline:
                if task.status in (StreamStatus.STOPPED, StreamStatus.FAILED):
                    break
                await asyncio.sleep(0.05)

    def on_checkpoint(self, checkpoint_path: str, version: int) -> None:
        """Training-manager hook: a new checkpoint just landed.

        Registered by :class:`~rome.manager.Manager`, so publishing a checkpoint
        and hot-swapping the streams are the same event. Non-blocking by design.
        """
        self.signal_reload(checkpoint_path)

    # -- status / shutdown --------------------------------------------------

    def get_status(self, stream: Optional[str] = None) -> List[StreamStatus]:
        """Status of every task, or of one group's tasks."""
        targets = self.stream_tasks if stream is None else self.tasks_for(stream)
        return [task.status for task in targets]

    def report(self) -> Dict[str, Any]:
        """Per-group summary for dashboards and logs.

        **Every field here is a single key read or local, and that is a property
        this call is required to keep** (asteer item 166). It is called from a
        campaign driver's event loop, where a scan that does not return takes the
        whole campaign's logging and reaping with it -- which is what happened in
        job 25077309, from the ``pending`` sum this method used to compute.
        ``tests/unit/test_stream_manager.py`` asserts the key-scan count is zero.
        """
        out: Dict[str, Any] = {}
        for name, config in self._configs.items():
            tasks = self.tasks_for(name)
            observed = [t.pending_observed_at for t in tasks]
            out[name] = {
                "kind": config.kind.value,
                "tasks": len(tasks),
                "status": [t.status.name for t in tasks],
                "pending": sum(t.pending for t in tasks),
                # None until a replica has claimed at least once: a depth of 0 that
                # nobody has measured is not the same claim as a measured 0.
                "pending_observed_at": (max((o for o in observed if o is not None),
                                            default=None)),
                # The *published* version, read from shared state — authoritative
                # and cross-process. A replica's own local_version lives in its
                # task process and does not come back to the driver, so reading
                # that would report 0 on a multi-process backend even while the
                # replica is serving the latest checkpoint.
                "model_version": int(self.ddict.get(MODEL_VERSION_KEY, 0)),
            }
        return out

    async def stop(self, stream: Optional[str] = None, wait_for_stop: bool = True,
                   timeout: float = 60.0) -> None:
        """Signal the stream tasks to stop, optionally waiting for them to finish.

        Stopping does not release the group dictionaries — results drained on
        the way down stay readable, which is the whole point of
        ``drain_on_stop``. Call :meth:`close` once those have been collected.
        """
        targets = self.stream_tasks if stream is None else self.tasks_for(stream)
        for task in targets:
            task.stop_event.set()
        if not wait_for_stop:
            return
        deadline = time.time() + timeout
        for task in targets:
            while time.time() < deadline:
                if task.status in (StreamStatus.STOPPED, StreamStatus.FAILED,
                                   StreamStatus.NOT_STARTED):
                    break
                await asyncio.sleep(0.05)

    def close(self, stream: Optional[str] = None) -> None:
        """Release the dictionaries this manager allocated for its groups.

        Separate from :meth:`stop` so a workflow can collect what the streams
        drained on the way down before their storage goes away. Idempotent.
        """
        # Request queues first, and every group's: a queue is always this manager's, even
        # when the group's dictionary was supplied by the workflow.
        for task in (self.stream_tasks if stream is None else self.tasks_for(stream)):
            task.close_request_queue()
        for name in (list(self._owned) if stream is None else [stream]):
            self._release_group(name)

    def _release_group(self, name: str) -> None:
        """Destroy a group's dictionary, if this manager allocated it.

        A dictionary the workflow supplied is left alone — it may well outlive
        the stream, and it is not ours to free.
        """
        group_ddict = self._owned.pop(name, None)
        self._group_ns.pop(name, None)
        if group_ddict is None:
            return
        destroy = getattr(group_ddict, "destroy", None)
        if destroy is None:
            return
        try:
            destroy()
        except Exception:  # noqa: BLE001 - teardown must not mask a real error
            traceback.print_exc()

    # -- helpers ------------------------------------------------------------

    def tasks_for(self, name: str) -> List[StreamTask]:
        return [t for t in self.stream_tasks if t.config.name == name]

    def _resolve_name(self, stream: Optional[str]) -> str:
        if stream is not None:
            return stream
        if len(self._configs) == 1:
            return next(iter(self._configs))
        if not self._configs:
            raise RuntimeError("no streams have been started")
        raise ValueError(
            f"several streams are running ({', '.join(sorted(self._configs))}); "
            "pass stream=<name>"
        )

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"<Stream groups={sorted(self._configs)} tasks={len(self.stream_tasks)}>"


# ---------------------------------------------------------------------------
# The stream task body
#
# Module-level, and taking only a StreamTask, on purpose. A Dragon execution
# backend runs the body in another process, so everything it closes over has to
# survive pickling. A StreamTask does: its DDict views and its Dragon events are
# transportable, and Dragon re-attaches the receiving process automatically. A
# bound method would also carry the Stream manager and therefore the workflow
# engine, which does not pickle -- and the symptom is a task that never starts
# rather than an error.
# ---------------------------------------------------------------------------

#: Seconds between heartbeat writes. The loop polls every ``poll_interval``
#: (0.1 s by default), so it only ASSIGNS its step in memory; a writer thread
#: puts that on disk at this cadence -- one small file per task every 5 s,
#: never one per loop iteration on a shared filesystem.
HEARTBEAT_INTERVAL_S = 5.0

#: A step older than this gets the loop thread's stack written, once per stuck
#: step. Below the design client's 110 s deadline, so a stall that will be
#: refused has a stack on disk before the first refusal (asteer Q3b).
HEARTBEAT_STUCK_S = 60.0


class StreamHeartbeat:
    """What a stream task's loop is doing, reported by its own process (asteer Q3b).

    Job ``25249809``: the ``pocket_preorg`` stream stopped answering at 28.4
    min with **zero failed reads** by its clients -- the stall was in the server
    producing answers, and nothing in the server said where. Two candidates
    were named and neither shown: :meth:`StreamTask.claim`'s ``keys()`` scan
    (the operation 25179321 showed hanging) and its ``pop(key, _MISSING)``
    raising on an absent key. **This distinguishes them without fixing either**:
    a hung scan reads ``step: claim`` with a growing age and a stack inside
    ``_keys``; a raise reads ``status: failed`` with the exception; a process
    that died reads a stale ``at``.

    **The writer is a separate daemon thread that touches neither the dictionary
    nor the event loop** -- a diagnostic that runs on the loop it reports on
    becomes part of what it measures (asteer rows 166, 148, 176). The loop's own
    cost is a tuple assignment per step. Never raises into the loop.
    """

    def __init__(self, task: "StreamTask", path: str, *,
                 interval: Optional[float] = None,
                 stuck_s: Optional[float] = None) -> None:
        self.task = task
        self.path = path
        self.stack_path = path[:-5] + ".stack.txt" if path.endswith(".json") else path + ".stack.txt"
        # The module constants are read at CALL time, so a test (or a campaign) can set them.
        self.interval = float(HEARTBEAT_INTERVAL_S if interval is None else interval)
        self.stuck_s = float(HEARTBEAT_STUCK_S if stuck_s is None else stuck_s)
        self._step: Tuple[str, float] = ("start", time.monotonic())
        self._loop_ident: Optional[int] = None
        self._dumped_for: Optional[float] = None
        self.loops = 0
        self.claimed = 0
        self.emitted = 0
        self.last_emit_mono: Optional[float] = None
        self.failed: Optional[str] = None
        self.stacks = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- called from the loop: assignments only -------------------------------
    def step(self, name: str) -> None:
        if self._loop_ident is None:
            self._loop_ident = threading.get_ident()
        self._step = (name, time.monotonic())

    def emitted_one(self) -> None:
        self.emitted += 1
        self.last_emit_mono = time.monotonic()

    # -- the writer ------------------------------------------------------------
    def start(self) -> "StreamHeartbeat":
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"rome-heartbeat-{self.task.config.name}-{self.task.index}")
        self._thread.start()
        return self

    def stop(self, failed: Optional[BaseException] = None) -> None:
        if failed is not None:
            self.failed = f"{type(failed).__name__}: {failed}"
        self._stop.set()
        self.write()              # the final state, whatever it is

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.write()

    def snapshot(self) -> Dict[str, Any]:
        name, started = self._step
        now, wall = time.monotonic(), time.time()
        status = getattr(self.task, "_status_local", None)
        return {
            "stream": self.task.config.name, "index": self.task.index,
            "pid": os.getpid(), "host": socket.gethostname(),
            "status": status.name if isinstance(status, Enum) else status,
            "step": name, "step_age_s": round(now - started, 3),
            "step_started_at": round(wall - (now - started), 3),
            "loops": self.loops, "claimed": self.claimed, "emitted": self.emitted,
            "reaped": getattr(self.task, "reaped", 0),
            "last_emit_at": (round(wall - (now - self.last_emit_mono), 3)
                             if self.last_emit_mono is not None else None),
            "failed": self.failed, "stacks": self.stacks,
            "at": round(wall, 3), "interval_s": self.interval,
        }

    def write(self) -> None:
        try:
            snap = self.snapshot()
            if (snap["step_age_s"] >= self.stuck_s and snap["step"] != "sleep"
                    and self._dumped_for != self._step[1]):
                self._dump_stack(snap)
                snap["stacks"] = self.stacks
            tmp = f"{self.path}.{os.getpid()}.tmp"
            with open(tmp, "w") as fh:
                fh.write(json.dumps(snap, separators=(", ", ": ")) + "\n")
            os.replace(tmp, self.path)
        except Exception as exc:  # noqa: BLE001 - an instrument must not fail what it watches
            log.warning("stream heartbeat: could not write %s: %s", self.path, exc)

    def _dump_stack(self, snap: Dict[str, Any]) -> None:
        """Append the loop thread's stack, once per stuck step."""
        self._dumped_for = self._step[1]
        frame = sys._current_frames().get(self._loop_ident) if self._loop_ident else None
        stack = "".join(traceback.format_stack(frame)) if frame is not None else "<loop thread not found>\n"
        self.stacks += 1
        with open(self.stack_path, "a") as fh:
            fh.write(f"=== {time.strftime('%Y-%m-%dT%H:%M:%S%z')} stream={snap['stream']} "
                     f"index={snap['index']} pid={snap['pid']} step={snap['step']} "
                     f"age={snap['step_age_s']:.1f}s\n{stack}\n")
        log.warning("stream '%s' #%d: step '%s' stuck %.0fs; stack written to %s (asteer Q3b)",
                    snap["stream"], snap["index"], snap["step"], snap["step_age_s"],
                    self.stack_path)


def _heartbeat_for(task: "StreamTask") -> Optional[StreamHeartbeat]:
    prefix = getattr(task.config, "state_path", None)
    if not prefix:
        return None
    try:
        return StreamHeartbeat(task, f"{prefix}.{task.config.name}.{task.index}.json").start()
    except Exception as exc:  # noqa: BLE001
        log.warning("stream heartbeat not started: %s", exc)
        return None


async def run_stream_task(task: "StreamTask") -> None:
    """The persistent loop: load a model, then process until told to stop."""
    ctx = StreamContext(task)
    config = task.config
    task.heartbeat = _heartbeat_for(task)
    try:
        initial_path = config.model_path or task.root.get(MODEL_PATH_KEY)
        if config.load_func is not None and initial_path is not None:
            ctx.model = _call_user(
                config.load_func, initial_path, ctx, **config.load_kwargs
            )
            task.model_path = initial_path
        task.local_version = int(task.root.get(MODEL_VERSION_KEY, 0))
        task.status = StreamStatus.RUNNING

        if config.stream_func is not None:
            await _call_user_async(config.stream_func, ctx)
        else:
            await _managed_loop(task, ctx)
    except asyncio.CancelledError:
        task.status = StreamStatus.STOPPED
        if task.heartbeat:
            task.heartbeat.stop()
        raise
    except Exception as exc:  # noqa: BLE001 - status carries the failure
        task.status = StreamStatus.FAILED
        traceback.print_exc()
        if task.heartbeat:
            task.heartbeat.stop(exc)
        raise
    else:
        task.status = StreamStatus.STOPPED
        if task.heartbeat:
            task.heartbeat.stop()


async def _managed_loop(task: "StreamTask", ctx: StreamContext) -> None:
    config = task.config
    hb = getattr(task, "heartbeat", None)
    mark = hb.step if hb else (lambda _name: None)
    while not task.stop_event.is_set():
        if hb:
            hb.loops += 1
        mark("reload")
        task.maybe_reload(ctx)
        mark("claim")
        batch = task.claim(config.batch_size)
        if not batch:
            mark("reap")
            task.reap_outputs()
            mark("sleep")
            await asyncio.sleep(config.poll_interval)
            continue
        if hb:
            hb.claimed += len(batch)
        mark("process")
        await _process_batch(task, ctx, batch)

    if config.drain_on_stop:
        task.status = StreamStatus.STOPPING
        while True:
            batch = task.claim(config.batch_size)
            if not batch:
                break
            await _process_batch(task, ctx, batch)


async def _process_batch(task: "StreamTask", ctx: StreamContext,
                         batch: List[Tuple[str, Any]]) -> None:
    """Run the workflow's code over one batch and publish the results.

    A failure is reported per-request rather than killing the stream: one
    malformed payload should not take down a task the rest of the campaign
    depends on.
    """
    request_ids = [rid for rid, _ in batch]
    payloads = [payload for _, payload in batch]
    try:
        results = await _call_user_async(task.config.process_func, payloads, ctx)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        for rid in request_ids:
            task.emit(rid, {"error": repr(exc)})
        return

    hb = getattr(task, "heartbeat", None)
    if hb:
        hb.step("emit")
    for rid, result in zip(request_ids, _align(results, len(request_ids))):
        task.emit(rid, result)
        if hb:
            hb.emitted_one()


# ---------------------------------------------------------------------------
# Calling workflow-supplied code
# ---------------------------------------------------------------------------

def _accepts_context(func: Callable) -> bool:
    """Whether ``func`` wants the ROME context as its second positional argument.

    Existing inference and reward code usually has the shape ``f(inputs)``.
    Adopting ROME should not force a signature change, so the context is only
    passed when there is somewhere to put it.
    """
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):  # builtins and other C callables
        return False
    if any(p.kind is p.VAR_POSITIONAL for p in sig.parameters.values()):
        return True
    positional = [
        p for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 2


def _user_args(func: Callable, arg: Any, ctx: Any) -> Tuple[Any, ...]:
    return (arg, ctx) if (ctx is not None and _accepts_context(func)) else (arg,)


async def _call_user_async(func: Callable, arg: Any, ctx: Any = None, **kwargs: Any) -> Any:
    """Call workflow code from the stream loop.

    A blocking function is pushed to a worker thread so one slow inference call
    cannot stall the other streams sharing this event loop.
    """
    args = _user_args(func, arg, ctx)
    if inspect.iscoroutinefunction(func):
        return await func(*args, **kwargs)
    result = await asyncio.to_thread(func, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def _call_user(func: Callable, arg: Any, ctx: Any = None, **kwargs: Any) -> Any:
    """Call workflow code from a synchronous point (model loading)."""
    result = func(*_user_args(func, arg, ctx), **kwargs)
    if inspect.isawaitable(result):
        raise TypeError(
            f"{getattr(func, '__name__', func)!r} is async, but load_func is "
            "called synchronously; make it a regular function"
        )
    return result


def _align(results: Any, expected: int) -> List[Any]:
    """Coerce whatever the workflow's function returned into ``expected`` results.

    A batch function returns a list; single-item code usually returns a bare
    value. Both are accepted so ``batch_size=1`` streams can reuse ordinary
    scalar-returning reward functions unchanged.
    """
    if isinstance(results, (list, tuple)):
        results = list(results)
        if len(results) == expected:
            return results
        if expected == 1:
            return [results]
        raise ValueError(
            f"stream function returned {len(results)} results for {expected} requests"
        )
    if expected == 1:
        return [results]
    raise ValueError(f"stream function returned a single result for {expected} requests")
