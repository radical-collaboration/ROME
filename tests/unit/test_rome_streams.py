"""The three surrogate streams, and the client end of the same wire.

Split in three. The serving functions -- `load_promoted` and `serve_requests` -- are plain
callables over a registry on disk, so most of this runs with no ROME runtime at all. The
client adapter is tested against a fake stream manager, because what is worth testing there
is the buffering, not ROME. And one test drives the real thing: a live `rome.Manager` on the
local backend, serving across a promotion, to assert the swap happens **in place**.

Skipped without `asteer`: a sibling checkout rather than a declared ROME dependency.
"""
from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

pytest.importorskip("asteer", reason="asteer is a sibling checkout, not a ROME dependency")

from asteer.contracts import (  # noqa: E402
    ModelManifest,
    PromotionDecision,
    PromotionOutcome,
    SurrogateRequest,
    SurrogateResponse,
    to_mapping,
)
from asteer.registry import ModelRegistry  # noqa: E402

from examples.impress.small_molecule_binding.streams import (  # noqa: E402
    MODEL_B,
    RESIDENT_FROM,
    SURROGATE_OUTPUT_TTL_S,
    RomeSurrogateStream,
    ServedModel,
    Unavailable,
    checkpoint_recorder,
    load_promoted,
    preorg_stream,
    serve_requests,
    surrogate_stream,
)

VALUES = {"preorg_rmsd": 1.25, "induced_fit_risk": 0.4}
SIGMAS = {"preorg_rmsd": 0.3}


# -- fixtures ----------------------------------------------------------------


def _publish(root, model_id: str, version: int) -> ModelRegistry:
    registry = ModelRegistry(root)
    registry.publish(ModelManifest(
        model_id=model_id, version=version, trained_at="2026-11-21T00:00:00Z",
        corpus_size=20, git_sha="", nll=1.0, logo_r2=0.4, holdout_n=5,
        min_holdout_n=4, min_effect_size=0.1))
    return registry


def _promote(root, model_id: str, version: int) -> None:
    ModelRegistry(root).promote(PromotionDecision(
        decision_id=f"dec-{version}", model_id=model_id, to_version=version,
        outcome=PromotionOutcome.PROMOTE, decided_at="2026-11-21T00:00:00Z",
        rationale="the test's controller"))


def _build(version_dir: str, manifest: Any):
    """A predictor that reports which version produced it, so a swap is observable."""
    def predict(features):
        return ({**VALUES, "served_version": float(manifest.version)}, SIGMAS)
    return predict


def _request(model_id: str = MODEL_B, request_id: str = "req-1") -> SurrogateRequest:
    return SurrogateRequest(request_id=request_id, model_id=model_id,
                            features={"structure": "/tmp/d.pdb", "pocket_selection": "A10-A20"},
                            design_campaign_id="camp-1", node_id="nd-7")


# -- the promoted pointer is the authority -----------------------------------


def test_the_promoted_version_is_what_gets_served(tmp_path):
    _publish(tmp_path, MODEL_B, 0)
    _publish(tmp_path, MODEL_B, 1)
    _promote(tmp_path, MODEL_B, 1)
    served = load_promoted(None, None, model_id=MODEL_B, registry_root=str(tmp_path),
                           build=_build)
    assert isinstance(served, ServedModel) and served.version == 1


def test_publishing_a_newer_version_changes_nothing_until_it_is_promoted(tmp_path):
    """The gap between publish and promote is CON-6, and this is it from the stream's side."""
    _publish(tmp_path, MODEL_B, 0)
    _promote(tmp_path, MODEL_B, 0)
    first = load_promoted(None, None, model_id=MODEL_B, registry_root=str(tmp_path),
                          build=_build)
    _publish(tmp_path, MODEL_B, 1)
    # A publication is exactly what makes ROME call `load_func` again, which is why the
    # re-resolve matters: the trigger fires and the answer does not move.
    second = load_promoted("/some/checkpoint/v1", None, model_id=MODEL_B,
                           registry_root=str(tmp_path), build=_build)
    assert first.version == second.version == 0


def test_the_handed_checkpoint_path_is_not_what_decides(tmp_path):
    """ROME hands the newest published checkpoint. Publication is not promotion."""
    _publish(tmp_path, MODEL_B, 0)
    _publish(tmp_path, MODEL_B, 1)
    _promote(tmp_path, MODEL_B, 0)
    served = load_promoted(str(tmp_path / MODEL_B / "v1"), None, model_id=MODEL_B,
                           registry_root=str(tmp_path), build=_build)
    assert served.version == 0


def test_nothing_promoted_serves_nothing_and_says_so(tmp_path):
    _publish(tmp_path, MODEL_B, 0)
    served = load_promoted(None, None, model_id=MODEL_B, registry_root=str(tmp_path),
                           build=_build)
    assert isinstance(served, Unavailable)
    assert "only the controller promotes" in served.reason
    payload = serve_requests([to_mapping(_request())], _Ctx(served))[0]
    assert "error" in payload and "preorg_rmsd" not in payload


def test_a_promoted_version_that_will_not_load_is_an_outage_not_a_crash(tmp_path):
    _publish(tmp_path, MODEL_B, 0)
    _promote(tmp_path, MODEL_B, 0)

    def broken(version_dir, manifest):
        raise FileNotFoundError(f"no weights in {version_dir}")

    served = load_promoted(None, None, model_id=MODEL_B, registry_root=str(tmp_path),
                           build=broken)
    assert isinstance(served, Unavailable)
    assert "is promoted but did not load" in served.reason


# -- CON-5, by construction --------------------------------------------------


class _Ctx:
    def __init__(self, model: Any) -> None:
        self.model = model


def _served(tmp_path, version: int = 0) -> ServedModel:
    _publish(tmp_path, MODEL_B, version)
    _promote(tmp_path, MODEL_B, version)
    return load_promoted(None, None, model_id=MODEL_B, registry_root=str(tmp_path),
                         build=_build)


def test_every_response_carries_the_model_and_the_version(tmp_path):
    payload = serve_requests([to_mapping(_request())], _Ctx(_served(tmp_path)))[0]
    assert payload["model_id"] == MODEL_B and payload["version"] == 0
    assert payload["values"]["preorg_rmsd"] == 1.25
    assert payload["sigmas"] == {"preorg_rmsd": 0.3}


def test_a_response_cannot_be_built_without_attribution():
    """CON-5 'by construction', asserted by trying. The contract is the only constructor
    `ServedModel.respond` uses, so what it refuses, the stream cannot emit."""
    with pytest.raises(ValueError, match="untraceable"):
        SurrogateResponse(request_id="r", model_id="", version=0)
    with pytest.raises(ValueError, match="unversioned"):
        SurrogateResponse(request_id="r", model_id=MODEL_B, version=-1)


def test_a_request_for_another_model_is_refused_rather_than_answered(tmp_path):
    payload = serve_requests([to_mapping(_request(model_id="aff_delta"))],
                             _Ctx(_served(tmp_path)))[0]
    assert "error" in payload and "CON-5" in payload["error"]


def test_a_malformed_payload_costs_one_request_and_not_the_batch(tmp_path):
    ctx = _Ctx(_served(tmp_path))
    payloads = [to_mapping(_request(request_id="good-1")), {"nonsense": True},
                to_mapping(_request(request_id="good-2"))]
    results = serve_requests(payloads, ctx)
    assert results[0]["model_id"] == MODEL_B and results[2]["model_id"] == MODEL_B
    assert "error" in results[1]


def test_a_predictor_that_raises_costs_one_request(tmp_path):
    def exploding(version_dir, manifest):
        def predict(features):
            raise RuntimeError("the pocket has no atoms")
        return predict

    _publish(tmp_path, MODEL_B, 0)
    _promote(tmp_path, MODEL_B, 0)
    served = load_promoted(None, None, model_id=MODEL_B, registry_root=str(tmp_path),
                           build=exploding)
    payload = serve_requests([to_mapping(_request())], _Ctx(served))[0]
    assert "error" in payload and "the pocket has no atoms" in payload["error"]


def test_a_task_that_never_loaded_anything_refuses(tmp_path):
    payload = serve_requests([to_mapping(_request())], _Ctx(None))[0]
    assert "error" in payload and "loaded no model" in payload["error"]


# -- the config --------------------------------------------------------------


def test_the_stream_config_names_functions_a_remote_task_can_import(tmp_path):
    """A closure would work on the local backend and silently fail to cross a process."""
    config = preorg_stream(_build, registry_root=str(tmp_path))
    for func in (config.load_func, config.process_func):
        assert func.__name__ != "<lambda>"
        assert getattr(__import__(func.__module__, fromlist=["_"]), func.__name__) is func


def test_the_registry_root_is_the_model_path_because_rome_needs_one(tmp_path):
    """`rome/stream.py:714` and `:365` call `load_func` only when a path is present, so a
    `None` here would mean the loader never ran and the stream served nothing forever."""
    config = preorg_stream(_build, registry_root=str(tmp_path))
    assert config.model_path == str(tmp_path)
    assert config.name == MODEL_B and config.num_gpus == 0
    config.validate()


def test_residency_is_a_recorded_default_rather_than_an_accident():
    assert RESIDENT_FROM[MODEL_B] == "M2", "B is called once per particle per resampling event"
    assert set(RESIDENT_FROM.values()) == {"M2", "M4"}


def test_an_override_reaches_the_config(tmp_path):
    config = surrogate_stream(MODEL_B, _build, registry_root=str(tmp_path), num_streams=3)
    assert config.num_streams == 3


# -- the checkpoint hook -----------------------------------------------------


def test_the_checkpoint_recorder_records_and_does_nothing_else():
    """ROME runs checkpoint callbacks inline on the manager's event loop inside a bare
    `except Exception: traceback.print_exc()`, so work here is blocking and swallowed."""
    recorder = checkpoint_recorder()
    recorder("/no/such/path/v1", 1)
    recorder("/no/such/path/v2", 2)
    assert (recorder.artifact, recorder.version) == ("/no/such/path/v2", 2)
    assert recorder.history == [("/no/such/path/v1", 1), ("/no/such/path/v2", 2)]


# -- the client adapter ------------------------------------------------------


class _FakeStreamManager:
    """`submit` and `pop_output`, which is all `RomeSurrogateStream` uses.

    Answers land in one shared output map, as they do in ROME's `OUTPUT_NS`, so a client that
    took more than its own key would take a peer's answer. **`get_outputs` refuses**: the client
    must never scan the group (asteer rows 183, 198), and a test that let it would pass for the
    wrong reason.
    """

    def __init__(self, responder) -> None:
        self.responder = responder
        self.outputs: dict = {}
        self.lock = threading.Lock()

    def submit(self, payload, stream=None, request_id=None):
        record = {"request_id": request_id, "result": self.responder(payload),
                  "stream": stream, "model_version": 0}
        with self.lock:
            self.outputs[request_id] = record
        return request_id

    def pop_output(self, request_id, stream=None):
        with self.lock:
            return self.outputs.pop(request_id, None)

    def get_outputs(self, stream=None, consume=True):
        raise AssertionError("the design client scanned the group: get_outputs was called")


def _responder(payload):
    return to_mapping(SurrogateResponse(
        request_id=payload["request_id"], model_id=payload["model_id"], version=2,
        values=VALUES, sigmas=SIGMAS))


def test_the_client_decodes_one_response(tmp_path):
    client = RomeSurrogateStream(_FakeStreamManager(_responder), MODEL_B)
    response = client.score(_request())
    assert isinstance(response, SurrogateResponse)
    assert response.attribution == (MODEL_B, 2)


def test_two_threads_scoring_at_once_each_get_their_own_answer():
    """Every answer sits in one shared map. The old client drained it whole and needed a buffer
    so one caller did not eat another's record; a pop by key takes only its own."""
    client = RomeSurrogateStream(_FakeStreamManager(_responder), MODEL_B, timeout=5.0)
    got: dict = {}

    def run(n: int) -> None:
        got[n] = client.score(_request(request_id=f"req-{n}"))

    threads = [threading.Thread(target=run, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert len(got) == 6
    assert {r.request_id for r in got.values()} == {f"req-{n}" for n in range(6)}


def test_an_error_payload_becomes_a_raise_and_never_a_number():
    def refuse(payload):
        return {"error": "no promoted version", "request_id": payload["request_id"]}

    client = RomeSurrogateStream(_FakeStreamManager(refuse), MODEL_B)
    with pytest.raises(RuntimeError, match="no promoted version"):
        client.score(_request())


def test_a_silent_stream_times_out_rather_than_defaulting():
    class _Silent(_FakeStreamManager):
        def pop_output(self, request_id, stream=None):
            return None

    client = RomeSurrogateStream(_Silent(_responder), MODEL_B, timeout=0.2,
                                 poll_interval=0.02)
    with pytest.raises(TimeoutError, match="did not answer"):
        client.score(_request())


# -- both ends of the wire ---------------------------------------------------


def test_impress_as_client_scores_against_this_stream_unchanged(tmp_path):
    """EI.10's clients were written against a fake honouring the frozen contract. This is
    the other end of the same wire, and nothing in `asteer_design_agents` changes for it."""
    pytest.importorskip("impress_a", reason="impress-a is a sibling checkout")
    from impress_a.tools import asteer_design_agents as clients

    client = RomeSurrogateStream(_FakeStreamManager(_responder), MODEL_B)
    with clients.bound_stream(clients.MODEL_B, client):
        response = asyncio.run(
            clients._ask(clients.MODEL_B, {"structure": "/tmp/d.pdb"}, None, "camp-1"))
    assert response.attribution == (MODEL_B, 2)

    payload = clients._payload("preorg_score", response, {"preorg_rmsd": 1.25}, "/tmp/d.pdb")
    assert payload["model_versions"] == {"preorg_rmsd": f"{MODEL_B}@v2"}


def test_impress_as_ask_reaches_score_async_on_the_real_client(monkeypatch):
    """**The production joint.** `_ask` must take the async path on the class the campaign
    actually binds (`workflows.py` binds a `RomeSurrogateStream`), not only on a fixture. With
    the synchronous `score` made to refuse, a successful `_ask` can only have come through
    `score_async` -- and the fake manager refuses `get_outputs`, so no scan happened either."""
    pytest.importorskip("impress_a", reason="impress-a is a sibling checkout")
    from impress_a.tools import asteer_design_agents as clients

    def refuse(self, request):
        raise AssertionError("_ask used the synchronous score on RomeSurrogateStream")

    monkeypatch.setattr(RomeSurrogateStream, "score", refuse)
    client = RomeSurrogateStream(_FakeStreamManager(_responder), MODEL_B)
    with clients.bound_stream(clients.MODEL_B, client):
        response = asyncio.run(
            clients._ask(clients.MODEL_B, {"structure": "/tmp/d.pdb"}, None, "camp-1"))
    assert response.attribution == (MODEL_B, 2)


def test_an_outage_reaches_impress_a_as_stream_unavailable(tmp_path):
    pytest.importorskip("impress_a", reason="impress-a is a sibling checkout")
    from impress_a.tools import asteer_design_agents as clients

    def refuse(payload):
        return {"error": "no promoted version", "request_id": payload["request_id"]}

    client = RomeSurrogateStream(_FakeStreamManager(refuse), MODEL_B)
    with clients.bound_stream(clients.MODEL_B, client):
        with pytest.raises(clients.StreamUnavailable):
            asyncio.run(clients._ask(clients.MODEL_B, {"structure": "/tmp/d.pdb"}, None, None))


# -- the swap, in place, against real ROME -----------------------------------

#: Strong references, for the reason `asteer/tests/test_rome_reload.py` gives: `id()` is only
#: unique among live objects, so a freed context and a new one at the same address would read
#: as the same one -- which is precisely the conclusion drawn from it.
LOAD_CONTEXTS: list = []


def recording_load(model_path, ctx, **kwargs):
    """`load_promoted`, with the context it was handed recorded.

    Module-level because `load_func` must be importable by name; it records only because the
    local backend runs the stream task in this process.
    """
    LOAD_CONTEXTS.append(ctx)
    return load_promoted(model_path, ctx, **kwargs)


async def _drive(root) -> dict:
    from radical.asyncflow import LocalExecutionBackend, WorkflowEngine

    import rome

    backend = await LocalExecutionBackend(ThreadPoolExecutor())
    flow = await WorkflowEngine.create(backend=backend)
    manager = rome.Manager(
        flow,
        # `min_samples` far above anything added, so no training round ever runs: this test
        # is about the promotion path, and a publish firing would confuse which trigger
        # moved the version.
        data_config=rome.DataConfig(min_samples=10**6),
        stream_configs=[preorg_stream(_build, registry_root=str(root),
                                      load_func=recording_load, poll_interval=0.02)],
    )
    await manager.start()
    seen = {}
    try:
        client = RomeSurrogateStream(manager.stream, MODEL_B, timeout=20.0)
        # In a thread, not on this loop. `score` blocks, and the stream task it is waiting
        # for is a coroutine on this same loop -- calling it here deadlocks, which is how
        # this test first failed. impress-a runs tool bodies on a thread pool, so a thread
        # is also what the deployment actually does.
        seen["before"] = (await asyncio.to_thread(
            client.score, _request(request_id="before"))).version
        seen["task_before"] = manager.stream.tasks_for(MODEL_B)[0]
        _promote(root, MODEL_B, 1)
        await manager.stream.reload_model(stream=MODEL_B)
        seen["after"] = (await asyncio.to_thread(
            client.score, _request(request_id="after"))).version
        seen["task_after"] = manager.stream.tasks_for(MODEL_B)[0]
        seen["status"] = manager.stream.tasks_for(MODEL_B)[0].status.name
    finally:
        await manager.stop()
        await flow.shutdown()
    return seen


@pytest.fixture(scope="module")
def swap(tmp_path_factory) -> dict:
    pytest.importorskip("radical.asyncflow", reason="radical.asyncflow is not installed")
    root = tmp_path_factory.mktemp("registry")
    _publish(root, MODEL_B, 0)
    _publish(root, MODEL_B, 1)
    _promote(root, MODEL_B, 0)
    LOAD_CONTEXTS.clear()
    return asyncio.run(_drive(root))


def test_the_served_version_climbs_when_the_controller_promotes(swap):
    assert swap["before"] == 0
    assert swap["after"] == 1, (
        "the promotion is the event that changes what is served; nothing was published "
        "between the two scores"
    )


def test_the_swap_happens_in_place(swap):
    """One `StreamContext` across both loads, and the task still RUNNING.

    ROME's reload path assigns the new model to `ctx.model` on the *existing* context, so one
    context holding two successive models is exactly what 'in place' means -- a restart would
    necessarily have produced a second context and a second task.
    """
    assert len(LOAD_CONTEXTS) >= 2, "the loader ran at startup and again on the reload"
    assert len({id(c) for c in LOAD_CONTEXTS}) == 1
    assert swap["task_before"] is swap["task_after"]
    assert swap["status"] == "RUNNING"


def test_the_response_version_is_the_promoted_one_not_romes_published_count(swap):
    """`ctx.model_version` is the newest published checkpoint this task has seen; the
    response carries the promoted version. The gap between them is CON-6."""
    assert swap["before"] != swap["after"]
    assert {swap["before"], swap["after"]} == {0, 1}


# ── A stream group's dictionary must be bounded (asteer item 183) ─────────────────────────────
#
# Job 25166319 captured the first stack of four jobs that ended in a dead window, and three
# threads were blocked inside one stream dictionary at the same moment, in three DIFFERENT
# operations: a scan (`_keys` under `Namespace.drain` under `Stream.get_outputs`), a write
# (`_put` under `Namespace.__setitem__` under `StreamTask.submit`) and a point get
# (`_recv_dmsg_and_val` under `Namespace.get` under `StreamTask.pending_observed_at`).
#
# So no call pattern is pathological and de-scanning fixes nothing -- the dictionary had
# stopped serving, and Dragon's default timeout is `None`. These pin the bound, not the
# behaviour: `allocate_store` ignores allocation kwargs off a Dragon runtime, so there is no
# bounded dictionary to observe here. The behaviour's confirmation is the next recurrence.


def test_a_stream_group_ships_a_bounded_dictionary():
    """THE MUTATION THIS EXISTS FOR: back to `None` and a hang has nothing to stop it."""
    from rome.stream import DEFAULT_STREAM_DDICT_KWARGS

    timeout = DEFAULT_STREAM_DDICT_KWARGS.get("timeout")
    assert timeout is not None, (
        "a stream group's DDict is unbounded again. Dragon's own default is None, and with it "
        "a blocked operation never returns -- item 183, where a design client sat 743 s "
        "against its own 110 s wait because that wait is checked BETWEEN polls")
    assert isinstance(timeout, (int, float)) and timeout > 0, timeout


def test_the_bound_is_a_per_operation_bound_and_not_a_round_trip_bound():
    """Sized against what it bounds: ONE put or get on a dictionary holding requests in
    flight, whose normal latency is far under a second -- not the whole round trip, which
    includes the model computing and is what a caller's own wait covers.

    An upper bound rather than an exact value, because the number is a judgement; what must
    not drift is its ORDER relative to a caller's wait.
    """
    from rome.stream import DEFAULT_STREAM_DDICT_TIMEOUT_S

    assert 1.0 <= DEFAULT_STREAM_DDICT_TIMEOUT_S <= 60.0, (
        f"{DEFAULT_STREAM_DDICT_TIMEOUT_S}s is not a per-operation bound. Above ~60 s it "
        f"starts to approach the callers' round-trip waits, and a bound at or above a "
        f"caller's wait leaves that caller's deadline unreachable -- which is the defect "
        f"item 183's stack showed")


def test_the_manager_dictionary_is_deliberately_left_unbounded():
    """Item 166 declined a BLANKET bound and was right to.

    None of the three blocked threads touched the manager's dictionary: it is a different
    allocation and it holds a corpus, which is meant to grow. Bounding a corpus rebuild is
    the breadth 166 refused, and this test is here so a later session does not "fix" the
    asymmetry without reading why it exists.
    """
    from rome.manager import DEFAULT_DDICT_KWARGS

    assert "timeout" not in DEFAULT_DDICT_KWARGS, (
        "the manager's DDict has been bounded too. That is the blanket bound item 166 "
        "declined -- re-read 166 and 183 before deciding it is right, and if it IS right, "
        "say so there rather than only here")



# NO TEST HERE THAT THE KWARG IS A REAL DRAGON PARAMETER, AND THE REASON IS THIS SUITE.
# `tests/conftest.py` stubs `dragon` out deliberately -- "force the stubs even when dragon is
# importable" -- so `DDict.__init__`'s signature in here belongs to a stub and says nothing
# about the installed package. A test over it would pass or fail for the wrong reason.
#
# Verified by hand instead, 2026-12-10, against the installed 0.15.0 in ve/asd_campaign:
#
#     python -c "import inspect; from dragon.data.ddict import DDict; \
#                p=inspect.signature(DDict.__init__).parameters; \
#                print('timeout' in p, p['timeout'].default)"
#     -> True None
#
# `timeout` is a real parameter and Dragon's own default is None. And `allocate_store` RAISES
# on an unknown kwarg inside a Dragon runtime rather than degrading to a local dict, so a bad
# name would be a loud failure on a node rather than a silent one.


# -- one wedged read does not stop another client (asteer row 183, job 25169005) -------------


class _WedgedPopManager(_FakeStreamManager):
    """A manager whose read blocks for one caller.

    Job `25169005`'s stack held one thread inside `ddict._keys` by way of the old drain, holding
    the client's lock, and three stopped at that lock. The lock is gone with the drain; this
    keeps the guarantee it was written for -- a stuck read costs its own caller only.
    """

    def __init__(self, responder, wedge_for: str) -> None:
        super().__init__(responder)
        self.wedge_for = wedge_for
        self.release = threading.Event()
        self.wedged = threading.Event()

    def pop_output(self, request_id, stream=None):
        if threading.current_thread().name == self.wedge_for:
            self.wedged.set()
            self.release.wait(timeout=30.0)
        return super().pop_output(request_id, stream=stream)


def test_one_wedged_read_does_not_stop_another_client_scoring():
    """**The regression test for row 183's second layer**, kept across the redesign."""
    manager = _WedgedPopManager(_responder, wedge_for="wedged")
    client = RomeSurrogateStream(manager, MODEL_B, timeout=10.0)
    done: dict = {}

    def wedged() -> None:
        try:
            done["wedged"] = client.score(_request(request_id="req-wedged"))
        except Exception as exc:  # noqa: BLE001
            done["wedged"] = exc

    def healthy() -> None:
        done["healthy"] = client.score(_request(request_id="req-healthy"))

    first = threading.Thread(target=wedged, name="wedged")
    first.start()
    assert manager.wedged.wait(timeout=10.0), "the wedged read never started"

    second = threading.Thread(target=healthy, name="healthy")
    second.start()
    second.join(timeout=15.0)
    assert not second.is_alive(), "a second client could not score while one read was blocked"
    assert done["healthy"].request_id == "req-healthy"

    manager.release.set()
    first.join(timeout=15.0)
    assert done["wedged"].request_id == "req-wedged", "the wedged client's answer waited for it"


def test_a_dictionary_that_refuses_every_read_is_refused_by_name_at_the_deadline():
    """**A failed read is counted, never looped on silently.** The client polls to its own
    deadline and then refuses, saying how many reads failed and the last error -- so a
    dictionary that has stopped serving is named rather than read as a slow model."""
    class _Refusing(_FakeStreamManager):
        def __init__(self) -> None:
            super().__init__(_responder)
            self.calls = 0

        def pop_output(self, request_id, stream=None):
            self.calls += 1
            raise TimeoutError("ddict operation exceeded 30.0s")

    manager = _Refusing()
    client = RomeSurrogateStream(manager, MODEL_B, timeout=0.3, poll_interval=0.02)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match=r"read\(s\) of its answer failed, the last with "
                                           r"TimeoutError: ddict operation exceeded"):
        client.score(_request())
    assert time.monotonic() - t0 < 5.0, "the refusal must come at the deadline, not after"
    assert manager.calls > 1, "one failed read is not a refusal; it polls on to the deadline"


def test_a_single_failed_read_is_not_a_refusal():
    """A slow read under load is not a wedged dictionary."""
    class _FlakyOnce(_FakeStreamManager):
        def __init__(self) -> None:
            super().__init__(_responder)
            self.failed = False

        def pop_output(self, request_id, stream=None):
            if not self.failed:
                self.failed = True
                raise TimeoutError("one slow read")
            return super().pop_output(request_id, stream=stream)

    client = RomeSurrogateStream(_FlakyOnce(), MODEL_B, timeout=10.0)
    assert client.score(_request()).attribution == (MODEL_B, 2)


# -- the async path (episode 2026-12-11-async-surrogate-score) --------------------------------


def test_concurrent_async_scorers_each_get_their_own_answer_and_never_scan():
    """Six coroutines on one loop, one shared output map. Each pops its own key; the fake
    refuses `get_outputs`, so this also proves the client never scans the group."""
    client = RomeSurrogateStream(_FakeStreamManager(_responder), MODEL_B, timeout=5.0)

    async def main():
        return await asyncio.gather(*(client.score_async(_request(request_id=f"req-{n}"))
                                      for n in range(6)))

    got = asyncio.run(main())
    assert [r.request_id for r in got] == [f"req-{n}" for n in range(6)]


def test_an_async_scorer_against_a_silent_stream_refuses_in_bounded_wall_time():
    class _Silent(_FakeStreamManager):
        def pop_output(self, request_id, stream=None):
            return None

    client = RomeSurrogateStream(_Silent(_responder), MODEL_B, timeout=0.3, poll_interval=0.02)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="did not answer"):
        asyncio.run(client.score_async(_request()))
    assert time.monotonic() - t0 < 5.0


def test_an_async_scorer_yields_its_loop_between_polls():
    """`score_async` sleeps with `await`, so another coroutine on the adapter's loop runs while
    it waits -- which a `time.sleep` would starve."""
    class _Late(_FakeStreamManager):
        def __init__(self) -> None:
            super().__init__(_responder)
            self.polls: list = []

        def pop_output(self, request_id, stream=None):
            self.polls.append(time.monotonic())
            return super().pop_output(request_id, stream) if len(self.polls) > 5 else None

    manager = _Late()
    client = RomeSurrogateStream(manager, MODEL_B, timeout=5.0, poll_interval=0.02)
    ticks = []

    async def ticker():
        for _ in range(3):
            ticks.append(time.monotonic())
            await asyncio.sleep(0.01)

    async def main():
        return await asyncio.gather(client.score_async(_request()), ticker())

    response, _ = asyncio.run(main())
    assert response.attribution == (MODEL_B, 2)
    # Counting ticks is not enough: a blocked loop still runs all three, AFTER the score.
    # (That weaker assertion let a `time.sleep` mutation pass.)
    first, last = manager.polls[0], manager.polls[-1]
    assert any(first < t < last for t in ticks), "no other coroutine ran while it waited"


def test_an_answer_for_another_request_is_refused():
    class _Crossed(_FakeStreamManager):
        def pop_output(self, request_id, stream=None):
            record = super().pop_output(request_id, stream)
            if record is not None:
                record = dict(record, result=dict(record["result"], request_id="someone-else"))
            return record

    client = RomeSurrogateStream(_Crossed(_responder), MODEL_B)
    with pytest.raises(RuntimeError, match="answered for someone-else"):
        client.score(_request())


def test_the_surrogate_streams_reap_what_nobody_collected_well_after_the_clients_wait(tmp_path):
    """A pop by key leaves an abandoned client's record behind, so the stream must reap; and the
    reaper must never beat a slow-but-live client (110 s wait + 30 s per-operation bound)."""
    config = preorg_stream(_build, registry_root=str(tmp_path))
    assert config.output_ttl == SURROGATE_OUTPUT_TTL_S
    assert SURROGATE_OUTPUT_TTL_S > 2 * (110.0 + 30.0)


def test_the_surrogate_stream_takes_its_heartbeat_path_from_the_driver_env(monkeypatch, tmp_path):
    """asteer Q3b: read in the driver, carried in the pickled config; unset writes nothing."""
    from examples.impress.small_molecule_binding import streams as sm

    monkeypatch.setenv(sm.STREAM_STATE_ENV, str(tmp_path / "s"))
    assert surrogate_stream(MODEL_B, _build, registry_root=str(tmp_path)).state_path == \
        str(tmp_path / "s")
    monkeypatch.delenv(sm.STREAM_STATE_ENV)
    assert surrogate_stream(MODEL_B, _build, registry_root=str(tmp_path)).state_path is None
