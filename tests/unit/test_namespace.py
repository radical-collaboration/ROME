"""The DDict layout ROME's cross-node correctness rests on."""

from rome.utils import Namespace


def test_namespace_prefixes_keys(ddict):
    ns = Namespace(ddict, "rome|")
    ns["a"] = 1
    assert ddict == {"rome|a": 1}
    assert ns["a"] == 1


def test_child_namespaces_share_the_ddict(ddict):
    root = Namespace(ddict, "rome|")
    records = root.namespace("record")
    records["x"] = {"uid": "x"}
    assert ddict["rome|record|x"] == {"uid": "x"}
    assert records.keys() == ["x"]
    # The parent sees the child's keys, prefixed.
    assert root.keys("record|") == ["record|x"]


def test_namespace_accepts_non_string_segments(ddict):
    ns = Namespace(ddict, "").namespace("req", 3)
    ns["r1"] = "payload"
    assert ddict == {"req|3|r1": "payload"}


def test_get_and_pop_defaults(ddict):
    ns = Namespace(ddict, "n|")
    assert ns.get("missing") is None
    assert ns.get("missing", 7) == 7
    assert ns.pop("missing", "fallback") == "fallback"
    ns["k"] = "v"
    assert ns.pop("k") == "v"
    assert "k" not in ns


def test_prefix_scan_ignores_other_namespaces(ddict):
    root = Namespace(ddict, "rome|")
    root.namespace("record")["a"] = 1
    root.namespace("meta")["b"] = 2
    ddict["someone_elses_key"] = 3
    assert root.namespace("record").keys() == ["a"]
    assert root.namespace("meta").values() == [2]
    # The host workflow's own keys are untouched by a ROME scan.
    assert ddict["someone_elses_key"] == 3


def test_drain_removes_what_it_returns(ddict):
    ns = Namespace(ddict, "q|")
    for i in range(5):
        ns[f"r{i}"] = i
    first = ns.drain(limit=2)
    assert len(first) == 2
    assert len(ns.keys()) == 3
    rest = ns.drain()
    assert len(rest) == 3
    assert ns.keys() == []


def test_drain_is_a_claim_protocol(ddict):
    """Two consumers draining the same queue never get the same item."""
    ns = Namespace(ddict, "q|")
    for i in range(10):
        ns[f"r{i}"] = i

    consumer_a = Namespace(ddict, "q|").drain(limit=4)
    consumer_b = Namespace(ddict, "q|").drain(limit=10)

    keys_a = {k for k, _ in consumer_a}
    keys_b = {k for k, _ in consumer_b}
    assert not (keys_a & keys_b)
    assert len(keys_a | keys_b) == 10


def test_increment_starts_from_zero(ddict):
    ns = Namespace(ddict, "n|")
    assert ns.increment("count") == 1
    assert ns.increment("count", 4) == 5
    assert ns["count"] == 5


# -- the thread handle carries the creator's bound (asteer 183, job 25174284) ------------


class _FakeDDict(dict):
    """A mapping that serializes and attaches, like a Dragon ``DDict`` and unlike a ``dict``.

    Enough of the shape that :func:`rome.utils.thread_handle` takes the attach path: a
    ``serialize``, a classmethod ``attach`` with Dragon's own keyword-only ``timeout=None``,
    and a **read-only** ``timeout`` property, which is what a real ``DDict`` has and why the
    bound can only be read off the creator.
    """

    attached: list = []

    def __init__(self, *args, timeout=None, **kw):
        super().__init__(*args, **kw)
        self._timeout = timeout

    @property
    def timeout(self):
        return self._timeout

    def serialize(self):
        return f"fake-ddict-{id(self)}"

    @classmethod
    def attach(cls, serialized, *, timeout=None, trace=False):
        handle = cls(timeout=timeout)
        cls.attached.append((serialized, timeout))
        return handle


def _fresh_thread_local():
    """`thread_handle` caches per thread; tests must not read each other's handles."""
    import rome.utils as utils
    import threading

    utils._thread_local = threading.local()
    _FakeDDict.attached = []


def test_the_thread_handle_attaches_with_the_creators_timeout():
    """**The defect job `25174284` paid for, and it is one missing argument.**

    `stream.py` shipped a 30 s per-operation bound and four design clients still sat inside
    `ddict._keys` for twelve minutes, because `thread_handle` attached without a timeout and
    `DDict.attach`'s own default is `None` -- Dragon's *unbounded*. **The handle it returns is
    the only one any operation uses**: `Namespace._target` returns it, never the object
    `allocate_store` built. So a bound on the constructor was configuration that nothing read.
    """
    from rome.utils import thread_handle

    _fresh_thread_local()
    creator = _FakeDDict(timeout=30.0)
    handle = thread_handle(creator, creator.serialize())
    assert handle is not creator, "a shared handle is the FLI-channel corruption this avoids"
    assert _FakeDDict.attached == [(creator.serialize(), 30.0)], (
        "the attach must carry the creator's bound; without it the handle waits forever "
        "however the dictionary was constructed")
    assert handle.timeout == 30.0


def test_an_unbounded_creator_still_attaches_unbounded():
    """**The corpus dictionary is deliberately unbounded and must stay so** (backlog 166).

    `None` here is not an assumption about what the creator wanted -- it is the creator's own
    answer, read off it rather than defaulted.
    """
    from rome.utils import thread_handle

    _fresh_thread_local()
    creator = _FakeDDict(timeout=None)
    thread_handle(creator, creator.serialize())
    assert _FakeDDict.attached == [(creator.serialize(), None)]


def test_a_mapping_without_a_timeout_attaches_unbounded_rather_than_failing():
    """A backing that serializes but carries no bound must not break the stream path."""
    from rome.utils import thread_handle

    class _NoTimeout(dict):
        seen: list = []

        def serialize(self):
            return "no-timeout"

        @classmethod
        def attach(cls, serialized, *, timeout=None, trace=False):
            cls.seen.append(timeout)
            return cls()

    _fresh_thread_local()
    thread_handle(_NoTimeout(), "no-timeout")
    assert _NoTimeout.seen == [None]


def test_the_namespace_reads_through_the_attached_handle_not_the_creator():
    """`Namespace._target` is the per-thread handle, which is why the bound has to be there.

    Asserted rather than assumed: this is the indirection that made a constructor timeout
    invisible, and a future refactor that read `self._ddict` directly would reintroduce the
    thread-safety bug this exists to avoid.
    """
    from rome.utils import Namespace

    _fresh_thread_local()
    creator = _FakeDDict(timeout=30.0)
    ns = Namespace(creator, "")
    target = ns._target
    assert target is not creator
    assert target.timeout == 30.0
