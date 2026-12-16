"""Phase II's entry point: three ASD surrogates, trained from the label store and served.

A sibling of ``impress_r/interface_targeting/run_interface_targeting_rome.py``, and it is
deliberately a *different kind* of runner. That one drives an IMPRESS campaign and learns one
stage's parameters from the campaign's own outputs. This one drives **nothing**: it is the
surrogate half of the system, and the thing it consumes -- measured physics labels -- is
produced by a design campaign running beside it, through ``asteer.labels_workflow``.

So the loop here has no pipelines and no ``adaptive_decision``. It has a pump::

    LabelQueue  ->  LabelCorpus.take()  ->  Manager.add_training_batch()  ->  commit()
                         (per consumer)        (ROME fires a round at min_samples)

and the three things that pump feeds: three trainers, three model registries, three streams.

Four decisions this file makes, each of which is a decision rather than a default
-------------------------------------------------------------------------------

**One engine, three managers (CON-1).** ``rome.Manager`` holds one trainer, and there are
three models, so there are three managers. Every one of them is handed *this* engine, which
is why ``rome/manager.py:205`` -- the branch that builds an engine when nobody handed one
over -- never runs here. It is also the only place a resource policy can attach, which is the
next decision.

Three managers means three shared dictionaries rather than one, and that is forced:
``manager.py:140`` namespaces every manager under a fixed ``rome|`` prefix, so three managers
over one dictionary would collide on ``model_path`` and ``model_version`` -- B's published
checkpoint would arrive as C's.

**The application declares a quantity; the middleware chooses the device.** No line in this
file names a GPU, a host or a node. Each trainer declares ``gpus`` -- a count -- and the
demand handed to the policy is *derived* from that count (:func:`_demand`), so the number is
written once. Placement is the middleware's: ``ResourcePolicy`` in ``node`` mode picks the
node and the devices and writes them into the task description as ``placement``.

**The node inventory has one source, and it is the backend.** ``NodeShape(cpus=…, gpus=…)``
hand-written in a runner is the same fact as the submit script's ``--gpus-per-node`` and
AuCaM's ``capacity``, stated a third time with nothing checking the three agree -- and a pool
claiming devices the job did not get does not fail, it places onto devices that are not
there. So :func:`node_specs` reads ``backend.topology()``, which rhapsody fills from the
Dragon runtime (``backends/execution/dragon.py:326``), and **narrows the GPU count by
``CUDA_VISIBLE_DEVICES``** because that probe is NVML's and NVML does not honour it. A
backend that reports no topology gets **no policy**, with the reason printed: inventing one
is the failure this is avoiding.

**One stream serves; two refuse by name.** ``streams.RESIDENT_FROM`` already says B is
resident from M2 and A and C from M4, and the reason shows up here as a missing
``Predict``: B has ``preorg_train_wrapper.preorg_predictor`` (features in, mean and sigma
out), while A's head scores *bags* comparably within a group only, and C's posterior lives on
the residual's PCA basis and has to be composed with the prior it corrects. Neither has a
single-request envelope yet. So all three streams are configured and A's and C's ``build``
*raises a named refusal*, which ``streams.load_promoted`` turns into an ``Unavailable`` the
client reports as ``StreamUnavailable``. It is a mechanism and not a comment: it cannot fire
until somebody promotes a version for A or C, which is the exact moment a guess would
otherwise be served.

What this file is NOT
---------------------

It is not a measurement of the placement chain. ``radical.asyncflow`` 0.7.0 -- the released
line every sibling repository pins -- has no ``policies`` module and no ``policy`` keyword on
``WorkflowEngine.create``; both live on the unmerged ``feature/policy-resource``. So
:func:`resource_policy` reports which of the two is missing and the engine is built without
one, which is the released middleware's own behaviour: every ready task goes to the backend
at once and the backend chooses the node. Running against the branch is EII.6's job.

It also does not place the streams, and cannot. A stream is an asyncflow *service*
(``rome/stream.py:166``) and services bypass the policy (``workflow_manager.py:1856-1859``),
so a resident stream's demand is read by nobody -- backlog item 58, stated here rather than
worked around, because the workaround costs a ``dragon.infrastructure.policy`` import in this
process and this process is the one CON-4 keeps clean.

Usage::

    dragon -s run_asd_surrogates_rome.py          # on an allocation
    ASD_RUN_SECONDS=60 dragon -s run_asd_surrogates_rome.py
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

# The example's own modules, importable either as a package from ROME's root or bare from
# this directory -- the sibling runner's pattern, for the same reason: an allocation runs
# `dragon -s run_asd_surrogates_rome.py` from inside this directory.
try:
    from examples.impress.small_molecule_binding import streams
    from examples.impress.small_molecule_binding.affdelta import (
        AffDeltaConfig, AffDeltaTrainer,
    )
    from examples.impress.small_molecule_binding.corpus import LabelCorpus
    from examples.impress.small_molecule_binding.liganchor import (
        LigAnchorConfig, LigAnchorTrainer,
    )
    from examples.impress.small_molecule_binding.preorg import (
        DEFAULT_PROPERTIES, PocketPreorgConfig, PocketPreorgTrainer,
    )
except ModuleNotFoundError:  # pragma: no cover - exercised by the allocation, not by tests
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import streams  # noqa: F401
    from affdelta import AffDeltaConfig, AffDeltaTrainer
    from corpus import LabelCorpus
    from liganchor import LigAnchorConfig, LigAnchorTrainer
    from preorg import DEFAULT_PROPERTIES, PocketPreorgConfig, PocketPreorgTrainer

import rome

#: Item 36's naming contract, read rather than restated. A `LabelRecord` carries the
#: *property* a measurement supersedes (`dg_corrected`), not the metric the tool reported
#: (`dg_abfe`). Reading the mapping here means the runner cannot be a fourth place the
#: correspondence is written -- and it stays right even though J6 has since fixed the two
#: drivers that defaulted to the metric, because passing the property explicitly is what a
#: runner should do whatever the defaults are. See backlog item 66.
from asteer.labels_workflow import PROPERTY_FOR_METRIC  # noqa: E402

ABFE_PROPERTY = PROPERTY_FOR_METRIC["dg_abfe"][0]

#: Model B's properties, **taken from `preorg.DEFAULT_PROPERTIES` rather than listed here**,
#: and still passed explicitly for the reason the comment above gives: a runner should name
#: what it wants whatever the defaults are.
#:
#: **This line used to carry its own tuple, and that was the FIFTH copy of the three-property
#: literal R2 was retyped into** (asteer backlog 212). R2 dropped `rotamer_entropy` as a
#: trained target in `DEFAULT_PROPERTIES`, `SERVED_PROPERTIES`, `PROPERTIES_FOR_MODEL`,
#: `PRIOR_VALUES` and both `preorg_score` specs -- and this driver put it back on every real
#: round, because `_one_trainer` passes this tuple into `PocketPreorgConfig(properties=...)`
#: and overrides the two-property default. Job `25394869`, the first promotion, published a
#: trained `pocket_preorg.rotamer_entropy` for exactly that reason.
#:
#: **It read as careful, which is why it survived a review that found the other four**: the
#: names were resolved through item 36's naming contract rather than spelled as bare strings.
#: A contract lookup over a hard-coded list is still a hard-coded list.
#:
#: Deriving it here means a property leaves Model B in ONE edit. The reason the old comment
#: gave for naming all three -- that a version serving two of `preorg_score`'s metrics and not
#: the third fails `metrics_reported` -- expired with R2b: the gate judges one property per
#: version now, and `preorg_score` asks each served id for its own metric.
#: No `PROPERTY_FOR_METRIC` lookup here, and that is not a shortcut. `DEFAULT_PROPERTIES`
#: already holds PROPERTY names; the contract maps a tool's METRIC to the property it
#: supersedes, and for Model B's three the two names coincide (`preorg_rmsd` -> `preorg_rmsd`).
#: Mapping a property through a metric table is a lookup that happens to be the identity, which
#: is how a reader comes to believe a translation is occurring. `ABFE_PROPERTY` above is the
#: real case: `dg_abfe` -> `dg_corrected`, where the names genuinely differ.
PREORG_PROPERTIES = tuple(DEFAULT_PROPERTIES)
PREORG_PROPERTY = PREORG_PROPERTIES[0]

__all__ = [
    "Settings", "Surrogate",
    "node_specs", "resource_policy", "visible_gpus",
    "anchor_build", "affdelta_build", "preorg_build",
    "build_surrogate", "build_surrogates", "pump", "refresh", "asd_surrogates_rome", "main",
]


# ── settings ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Settings:
    """Everything the run needs that is not the allocation. One source: the environment."""

    output_dir: str
    label_root: str
    registry_root: str
    checkpoint_root: str
    #: Residual artifact C reads and never rewrites; its PCA basis comes with it.
    residual_path: str = ""
    #: A's frozen encoder, and A's replay buffer, which must outlive a round (R8).
    encoder_path: str = ""
    buffer_path: str = ""
    min_samples: Dict[str, int] = field(default_factory=dict)
    trainer_gpus: Dict[str, int] = field(default_factory=dict)
    #: A stream task's GPUs. Zero by default because the featuriser Model B is pointed at is
    #: still a declared stand-in of width 2
    #: (`asteer.features.FEATURISERS["standin-1"].width`) and a five-member MLP over two
    #: inputs does not want a device. A real featuriser changes this number, not this comment.
    stream_gpus: int = 0
    poll_interval: float = 5.0
    max_rounds: Optional[int] = None
    run_seconds: float = 0.0
    #: Touch this file to wind the service down. A resident surrogate service needs a way to
    #: stop that is not SIGKILL, because SIGKILL loses an in-flight round's output directory.
    stop_file: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        here = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.abspath(
            os.environ.get("ASD_OUTPUT_DIR", os.path.join(here, "campaign_outputs"))
        )
        return cls(
            output_dir=output_dir,
            label_root=os.environ.get("ASD_LABEL_ROOT", os.path.join(output_dir, "labels")),
            registry_root=os.environ.get("ASD_REGISTRY_ROOT",
                                         os.path.join(output_dir, "models")),
            checkpoint_root=os.environ.get("ASD_CHECKPOINT_ROOT",
                                           os.path.join(output_dir, "rome_checkpoints")),
            residual_path=os.environ.get("ASD_RESIDUAL", ""),
            encoder_path=os.environ.get("ASD_ENCODER", ""),
            buffer_path=os.environ.get("ASD_BUFFER",
                                       os.path.join(output_dir, "liganchor_replay.jsonl")),
            min_samples={
                streams.MODEL_B: int(os.environ.get("ASD_MIN_SAMPLES_B", 20)),
                streams.MODEL_C: int(os.environ.get("ASD_MIN_SAMPLES_C", 5)),
                streams.MODEL_A: int(os.environ.get("ASD_MIN_SAMPLES_A", 8)),
            },
            trainer_gpus={
                streams.MODEL_B: int(os.environ.get("ASD_TRAIN_GPUS_B", 1)),
                # A GP recalibrated by ten to twenty points is seconds of CPU; asking for a
                # device would hold one for the whole round and use none of it.
                streams.MODEL_C: int(os.environ.get("ASD_TRAIN_GPUS_C", 0)),
                streams.MODEL_A: int(os.environ.get("ASD_TRAIN_GPUS_A", 1)),
            },
            stream_gpus=int(os.environ.get("ASD_STREAM_GPUS", 0)),
            poll_interval=float(os.environ.get("ASD_POLL_INTERVAL", 5.0)),
            max_rounds=(int(os.environ["ASD_MAX_ROUNDS"])
                        if os.environ.get("ASD_MAX_ROUNDS") else None),
            run_seconds=float(os.environ.get("ASD_RUN_SECONDS", 0.0)),
            stop_file=os.environ.get("ASD_STOP_FILE",
                                     os.path.join(output_dir, "STOP")),
        )


# ── the node inventory, derived once, from the allocation ─────────────────────


def visible_gpus(probed: int, visible: Optional[str] = None) -> int:
    """Narrow a probed GPU count by ``CUDA_VISIBLE_DEVICES``.

    rhapsody's topology fills ``gpus`` from a pynvml probe of the local node, and **NVML
    counts the devices the machine has, not the devices this job was given**: it does not
    honour ``CUDA_VISIBLE_DEVICES``. A pool built from the raw count on a shared node claims
    devices the job did not ask for, and the symptom is not an admission failure -- it is a
    task placed onto a device that is not there.

    An empty variable means *no devices*, which is CUDA's own reading of it, and an unset one
    means *no restriction*. A malformed entry is ignored rather than guessed at, and cannot
    widen the count.
    """
    if visible is None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return int(probed)
    allowed = [token for token in visible.split(",") if token.strip() != ""]
    return min(int(probed), len(allowed))


def node_specs(backend: Any) -> List[Dict[str, Any]]:
    """The allocation's nodes as ``{"name", "cpus", "gpus"}``, or ``[]`` when unknown.

    Two things worth knowing about what comes back, both from rhapsody's own docstring:

    * ``cores`` is **the Dragon pool's workers per node**, not the node's physical cores. For
      admission that is the right unit -- a task occupies a worker -- but it is not the
      number the submit script asks SLURM for, and the two differ by construction (Dragon's
      pool is ``max(1, num_cpus // 2)``, lowered to the cores the job's affinity allows).
    * ``gpus`` is a probe of the *local* node, assuming homogeneity. :func:`visible_gpus`
      bounds it; nothing can make it per-node without a per-node probe.

    ``[]`` is "topology unknown" and is returned unchanged rather than filled in, because
    every way of filling it in restates the inventory somewhere else.
    """
    try:
        topology = backend.topology()
    except Exception as exc:  # noqa: BLE001 -- an unreportable topology is not a crash
        print(f"[ASD] backend.topology() raised {type(exc).__name__}: {exc}", flush=True)
        return []
    specs: List[Dict[str, Any]] = []
    for node in topology or []:
        specs.append({
            "name": node.get("id") or None,
            "cpus": float(node.get("cores") or 0),
            "gpus": visible_gpus(int(node.get("gpus") or 0)),
        })
    return [spec for spec in specs if spec["cpus"] > 0]


def resource_policy(backend: Any, *, mode: str = "node") -> Tuple[Any, str]:
    """``(policy, why)``: a ``ResourcePolicy`` over the allocation, or ``None`` and the reason.

    Three reasons it comes back ``None``, and each is reported rather than inferred:

    1. ``radical.asyncflow.policies`` does not exist -- NO RELEASE carries it, 0.7.0 or
       0.8.0.
    2. It exists but ``WorkflowEngine.create`` takes no ``policy``; passing it would be a
       ``TypeError`` several frames from the cause.
    3. The backend reports no topology, so there is no inventory to build a pool from.

    Without a policy the engine behaves as the released middleware does: every ready task
    goes to the backend at once and the backend picks the node. That is a legitimate run --
    it is what every campaign to date has done -- and it is not the same run, so it is said
    out loud.
    """
    try:
        from radical.asyncflow.policies import (  # noqa: PLC0415
            NodeShape, Pool, ResourcePolicy,
        )
    except ImportError:
        # Measured on BOTH columns of an A/B, jobs 25086905 and 25087798 (asteer backlog
        # 171): `policies` is present on the 0.7.0 feature branch and ABSENT on the 0.8.0
        # release, so this branch is the permanent answer once the VE takes a release.
        # That is the cost of the move and it was taken knowingly -- nothing in the five
        # checkouts writes the `task["placement"]` key the branch exists for. The VE took
        # the releases on 2026-12-09, so from then on this is the path production runs.
        #
        # Do NOT tell the reader to set ASYNCFLOW_REF to the branch NAME, which this
        # message used to do: measured 2026-12-09, `feature/policy-resource` has moved to
        # `2c5e61aa`, 45 commits past the `70d61e73` the A/B actually measured, so the
        # branch name now installs something nobody here has run. The exact build is
        # saved as a wheel instead.
        return None, ("radical.asyncflow has no `policies` module: NO RELEASE carries a "
                      "ready-queue policy, 0.7.0 or 0.8.0. ResourcePolicy is on the "
                      "unmerged feature/policy-resource branch. To measure it, install "
                      "the exact commit the A/B used (70d61e73) -- the saved wheel at "
                      "ve/asd_campaign.middleware-0.7.0/ is that build; the branch name "
                      "has since moved on and is NOT it")
    import inspect  # noqa: PLC0415

    from radical.asyncflow import WorkflowEngine  # noqa: PLC0415
    if "policy" not in inspect.signature(WorkflowEngine.create).parameters:
        return None, ("radical.asyncflow has a `policies` module and "
                      "WorkflowEngine.create takes no `policy`: this install is between the "
                      "two, and passing one would raise TypeError inside the factory")

    specs = node_specs(backend)
    if not specs:
        return None, (f"{type(backend).__name__}.topology() reported no nodes, so there is "
                      "no inventory to build a Pool from. A hand-written NodeShape here "
                      "would be the node count's third spelling (item 59) and a Pool that "
                      "claims devices the job did not get places onto devices that are not "
                      "there")
    nodes = [NodeShape(cpus=spec["cpus"], gpus=spec["gpus"], name=spec["name"])
             for spec in specs]
    gpus = sum(node.gpus for node in nodes)
    return ResourcePolicy(Pool(nodes, mode=mode)), (
        f"ResourcePolicy over {len(nodes)} node(s), {gpus} GPU(s), mode={mode!r}, derived "
        f"from {type(backend).__name__}.topology()"
    )


# ── what each stream is handed, and what two of them refuse ───────────────────


def _sibling(name: str) -> Any:
    """Import a module that sits beside this file, **by path when a bare import cannot**.

    `from preorg_train_wrapper import preorg_predictor` resolves only when this directory is
    on `sys.path` -- true when this file runs as a script under `dragon -s`, false when it is
    imported as `examples.impress.small_molecule_binding.run_asd_surrogates_rome`, which is
    how every test and every package consumer reaches it.

    **That is J8's defect, found again by J8's method.** There, `preorg_predictor` carried
    `from streams import MODEL_B` and nothing had ever called the function, so nothing had
    found it. Here the same shape sat in `preorg_build`, and writing a test that actually
    calls Model C's new envelope is what surfaced it -- so both builds now go through this.

    The plain import is tried first, so a module already imported under its own name is reused
    rather than loaded twice under two identities: two copies of a wrapper means two
    `RESIDUAL_NAME` constants and two `Residual` classes that fail `isinstance`.
    """
    import importlib  # noqa: PLC0415
    import importlib.util  # noqa: PLC0415

    try:
        return importlib.import_module(name)
    except ModuleNotFoundError:
        pass
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover -- a missing sibling file
        raise ModuleNotFoundError(
            f"{name} is neither importable nor beside {__file__}"
        )
    module = importlib.util.module_from_spec(spec)
    # Registered before execution, so a wrapper that imports its own name resolves to the
    # module being built rather than starting a second copy of it.
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def preorg_build(version_dir: str, manifest: Any = None) -> streams.Predict:
    """Model B: the featuriser and the ensemble, both from the wrapper.

    Resolved inside the call, not at module scope, because the wrapper owns torch (CON-4) and
    this module is constructed in the driver process. The wrapper's own heavy imports are
    function-local too, so this would be safe either way -- it is written this way so that
    staying safe does not depend on the wrapper staying disciplined.
    """
    return _sibling("preorg_train_wrapper").preorg_predictor(version_dir, manifest)


def _no_envelope(model_id: str, what: str) -> None:
    raise NotImplementedError(
        f"{model_id} has a published model and no single-request `Predict` envelope: {what}. "
        f"`streams.RESIDENT_FROM[{model_id!r}]` already says this surrogate is resident from "
        "M4; this refusal is the same statement as a mechanism, so a promoted version cannot "
        "be served as a number nobody can account for. `streams.load_promoted` turns it into "
        "an `Unavailable` and the client into `StreamUnavailable`."
    )


def anchor_build(version_dir: str, manifest: Any = None) -> streams.Predict:
    """Model A: refuses, by name. See :func:`_no_envelope`."""
    _no_envelope(streams.MODEL_A, (
        "A's head is a `Scorer` over bags of atoms whose output is comparable *within a "
        "group only* (`liganchor_train_wrapper.py:57`), so a single request's score is not a "
        "quantity, and it reports no sigma at all"
    ))
    raise AssertionError("unreachable")  # pragma: no cover


def affdelta_build(version_dir: str, manifest: Any = None) -> streams.Predict:
    """Model C: the residual, the basis and the posterior, composed (J11).

    **This refused until J11**, and the refusal was accurate rather than lazy: C's GP lives on
    the residual's own PCA basis and predicts a *correction*, so serving `dg_corrected` means
    reading the residual artifact at load time and composing
    `Residual.predict(project(x))` with the posterior -- a composition, not an adapter. The
    composition now exists in the wrapper, which is where the arithmetic and torch belong.

    Resolved inside the call for the same reason `preorg_build` does it: the wrapper owns
    torch (CON-4) and this module is constructed in the driver process. Through `_sibling`,
    because a bare import of a sibling is J8's defect -- see that function.
    """
    return _sibling("affdelta_train_wrapper").affdelta_predictor(version_dir, manifest)


# ── one model's half of the loop ──────────────────────────────────────────────


@dataclass
class Surrogate:
    """One model: its manager, the corpus it consumes, and what it has published."""

    model_id: str
    manager: Any
    corpus: LabelCorpus
    recorder: streams.checkpoint_recorder


def _demand(task: Any, cpus: float = 1.0) -> Dict[str, Any]:
    """``task_description["demand"]``, derived from the trainer's own declared quantity.

    Written here and nowhere else, because ``TrainTask.gpus`` is already the number: a demand
    with its own ``gpus`` literal would be the same quantity stated twice, and the two would
    disagree the first time one of them was tuned. The policy reads ``demand`` (item 57); the
    backend ignores the key when there is no policy.
    """
    return {"demand": {"cpus": float(cpus), "gpus": int(getattr(task, "gpus", 0) or 0)}}


def _trainers(settings: Settings, only: Optional[str] = None) -> Dict[str, Any]:
    """The three drivers, or one of them. No heavy import here; each config names its wrapper.

    ``only`` builds **just that one**, which is what :func:`build_surrogate` needs: a caller
    bringing up one model supplies ``min_samples`` and ``trainer_gpus`` for one model, and
    constructing all three would raise ``KeyError`` on the other two. Found by writing the test
    (asteer backlog 127, option 3) -- the extraction looked like it cost two spare objects, and
    it also demanded two spare settings entries.

    The configs themselves live in :func:`_one_trainer`, once: a dict literal here beside a
    dispatch there would be two places to edit a model's wiring and one of them would be missed.
    """
    wanted = (only,) if only is not None else (streams.MODEL_B, streams.MODEL_C, streams.MODEL_A)
    return {model_id: _one_trainer(settings, model_id) for model_id in wanted}


def _one_trainer(settings: Settings, model_id: str) -> Any:
    """One driver, so a caller that owns one model supplies settings for one model."""
    gpus = settings.trainer_gpus
    if model_id == streams.MODEL_B:
        return PocketPreorgTrainer(
            PocketPreorgConfig(
                model_id=streams.MODEL_B,
                registry_root=settings.registry_root,
                properties=PREORG_PROPERTIES,
            ),
            gpus=gpus[streams.MODEL_B],
        )
    if model_id == streams.MODEL_C:
        return AffDeltaTrainer(
            AffDeltaConfig(
                model_id=streams.MODEL_C,
                registry_root=settings.registry_root,
                residual_path=settings.residual_path,
                property_name=ABFE_PROPERTY,
            ),
            gpus=gpus[streams.MODEL_C],
        )
    if model_id == streams.MODEL_A:
        return LigAnchorTrainer(
            LigAnchorConfig(
                model_id=streams.MODEL_A,
                registry_root=settings.registry_root,
                encoder_path=settings.encoder_path,
                buffer_path=settings.buffer_path,
                property_name=ABFE_PROPERTY,
                head_enabled=False,
            ),
            gpus=gpus[streams.MODEL_A],
        )
    raise KeyError(
        f"{model_id!r} is not one of the three models this project trains: "
        f"{[streams.MODEL_A, streams.MODEL_B, streams.MODEL_C]}"
    )


def _stream_build(model_id: str) -> Callable[..., streams.Predict]:
    """The builder for one SERVED id, which since R2b is not always a trained model's id.

    **Model B is served under one id per property** (`pocket_preorg.ligand_rmsf` and
    `pocket_preorg.preorg_rmsd`), each with its own registry pointer, while the model still
    trains once. A dict keyed on the three trained ids raised `KeyError` for all of them, so
    a per-property id could not be served at all -- and a campaign asking for one met the
    cold-start deadlock instead of a stream ([210] in asteer's backlog).

    The expansion is `asteer.promotion`'s, not a prefix split performed here: a second place
    that knows how an id decomposes is a second place that can disagree with the gate.
    """
    from asteer.promotion import promotable_ids  # noqa: PLC0415

    builders = {streams.MODEL_B: preorg_build,
                streams.MODEL_C: affdelta_build,
                streams.MODEL_A: anchor_build}
    if model_id in builders:
        return builders[model_id]
    for trained, served in ((m, promotable_ids(m)) for m in builders):
        if model_id in served:
            return builders[trained]
    raise KeyError(
        f"no stream builder for {model_id!r}: this project serves {sorted(builders)} and "
        f"the ids they expand to "
        f"{sorted(i for m in builders for i in promotable_ids(m))}"
    )


def build_surrogates(flow: Any, settings: Settings) -> List[Surrogate]:
    """Three managers over one engine, in the order their labels arrive.

    ``flow`` is required rather than optional: a manager handed ``None`` builds its own engine
    at ``start`` (``manager.py:205``), and three engines over one allocation is three
    schedulers competing for the same nodes with no policy between them.
    """
    if flow is None:
        raise ValueError(
            "build_surrogates needs the host engine. Passing None would have each manager "
            "build its own at start(), which is CON-1's whole objection -- and the resource "
            "policy attaches to an engine, so three engines is also three inventories"
        )
    os.makedirs(settings.output_dir, exist_ok=True)
    os.makedirs(settings.registry_root, exist_ok=True)

    return [build_surrogate(flow, settings, model_id) for model_id in _trainers(settings)]


def build_serving(flow: Any, settings: Settings, model_id: str) -> Surrogate:
    """The INFERENCE half alone: one stream, no trainer (asteer backlog 175).

    For a host that serves a model for the whole length of a job while something else decides
    when to retrain it. ``Manager.start`` starts a trainer only when one is configured
    (`manager.py:184`), so a manager built without one brings up its stream and nothing else.

    The weights come from the registry and not from this object: `streams.load_promoted`
    *"takes the pointer as its authority and the handed path as a trigger only"*, so a version
    published by another process -- or in another job -- is served as soon as the stream is
    told to look. That is the whole reason the two halves can be separated at all.
    """
    return build_surrogate(flow, settings, model_id, train=False)


def build_training(flow: Any, settings: Settings, model_id: str) -> Surrogate:
    """The TRAINING half alone: corpus, trainer and recorder, no stream (asteer backlog 175).

    For one round in a finite workflow. It needs no state from the serving half and keeps none
    of its own between rounds: `LabelCorpus.rebuild` reads the whole store back, because *"the
    store is the corpus; the DataManager is a materialised view of it"* (backlog 143), and
    `consumed/` is on disk, which is what makes a round that is a separate process -- or a
    separate job -- the ordinary case rather than a recovery path.
    """
    return build_surrogate(flow, settings, model_id, serve=False, auto_train=False)


def build_surrogate(
    flow: Any,
    settings: Settings,
    model_id: str,
    *,
    auto_train: Optional[bool] = None,
    serve: bool = True,
    train: bool = True,
) -> Surrogate:
    """One model's manager, corpus and recorder over the host's engine.

    **Extracted from :func:`build_surrogates`' loop so that one surrogate can be ONE AuCaM
    workflow** (asteer backlog 127, option 3). D3 settled that ROME's training in this project
    is *three workflow types, not one with a model argument* -- measured 2026-11-19, jobs
    ``24155998``/``24156746``: three resident streams plus vLLM fit with 28 task slots to spare
    -- and a campaign cannot declare three workflows against a function that only builds all
    three at once. `build_surrogates` is unchanged from a caller's view and still refuses
    ``flow=None`` above, which is the reason any of this is hosted rather than standalone.

    ``_trainers(settings)`` builds all three config objects and this takes one. Deliberate and
    cheap: that function's own docstring is *"No heavy import happens here; each config names
    its wrapper"*, so the two unused ones are a `TrainTask` instance each, and filtering inside
    it would put a model id in a function whose job is to name all of them.

    **``auto_train`` is a parameter here and has no default of its own.** ``None`` leaves
    ROME's (`trainer.py:181`, ``True``), which is what the standalone Phase II runner wants: it
    has no controller, so a polling loop firing at ``min_samples`` is the only thing that could
    start a round. A campaign passes ``False``, because there the controller decides -- the
    reason the retired `_rome_round` carried the same flag, and the thing option 2 gave away to
    ``$ASD_MIN_SAMPLES_B``.

    **``serve`` and ``train`` select the halves** (asteer backlog 175), and both default to on,
    so every existing caller gets what it got before. Prefer :func:`build_serving` and
    :func:`build_training` at a call site: they say which half is wanted in their name, and
    this function stays the one place the two halves are configured, so a number read by one
    is the same number read by the other. Turning both off is refused rather than returning a
    manager with nothing in it.
    """
    if not (serve or train):
        raise ValueError(
            f"build_surrogate({model_id!r}) was asked for neither half: serve=False and "
            "train=False leaves a manager with no stream and no trainer, which starts, "
            "reports healthy and does nothing"
        )
    recorder = streams.checkpoint_recorder()
    # ONE trainer object, named once: `_demand` derives the task's resource demand from the
    # SAME instance the config holds, so two calls here would hand the manager one trainer and
    # the policy another's demand. `only=` so that a caller bringing up ONE model need not
    # supply `min_samples` and `trainer_gpus` for the other two.
    trainer = _trainers(settings, only=model_id)[model_id] if train else None
    trainer_kwargs: Dict[str, Any] = {} if auto_train is None else {"auto_train": auto_train}
    trainer_config = (
        rome.TrainerConfig(
            trainer=trainer,
            checkpoint_dir=os.path.join(settings.checkpoint_root, model_id),
            poll_interval=settings.poll_interval,
            max_rounds=settings.max_rounds,
            task_description=_demand(trainer),
            on_checkpoint=recorder,
            max_consecutive_failures=int(os.environ.get("ASD_MAX_FAILURES", 3)),
            **trainer_kwargs,
        )
        if train
        else None
    )
    manager = rome.Manager(
        asyncflow=flow,
        data_config=rome.DataConfig(
            min_samples=settings.min_samples[model_id],
            # Selection already happened upstream, in `LabelCorpus`: a rank-based
            # sampler over a non-contiguous subset is why this project does not use
            # DataManager's watermark. So 'all' here is not a weaker filter, it is the
            # absence of a second one.
            sampling="all",
            # The only way a row is offered twice is a crash between `take` and
            # `commit`, which the take/commit split exists to allow. Keying on the
            # label id makes the replay a no-op instead of a duplicated label.
            dedup_key=_label_id,
        ),
        trainer_config=trainer_config,
        stream_configs=[
            streams.surrogate_stream(
                model_id, _stream_build(model_id),
                registry_root=settings.registry_root,
                num_gpus=settings.stream_gpus,
            )
        ] if serve else [],
    )
    return Surrogate(
        model_id=model_id,
        manager=manager,
        # One consumer per model over one store, each with its own `Consumed` set, and
        # `fraction=1.0`: these are measured physics labels, and selecting the best
        # third of a regression's own targets is a bias rather than a filter.
        corpus=LabelCorpus(settings.label_root, model_id, fraction=1.0),
        recorder=recorder,
    )


def _label_id(record: Dict[str, Any]) -> Any:
    """A corpus row's identity. Module-level so it survives being handed to a task."""
    return record.get("uid") or record.get("label_id")


def pump(surrogate: Surrogate) -> Dict[str, Any]:
    """Move whatever this model is owed from the label store into its ROME corpus.

    ``take`` then ``add`` then ``commit``, in that order and never collapsed: a crash between
    the second and the third leaves every record still owed, which is what a restart needs
    when a round's worth of labels cost GPU-hours each. ``Consumed.mark`` only unions, so the
    replayed commit is a no-op.
    """
    batch = surrogate.corpus.take()
    if not batch:
        return {"model_id": surrogate.model_id, "owed": 0, "added": 0}
    accepted = surrogate.manager.add_training_batch(list(batch.rows))
    taken = surrogate.corpus.commit(batch)
    return {"model_id": surrogate.model_id, "owed": len(batch),
            "added": len(accepted), "consumed_total": taken}


def refresh(surrogate: Surrogate) -> Dict[str, Any]:
    """Rebuild this model's ROME corpus from the label store, in full.

    **The store is the corpus; the DataManager is a materialised view of it** (backlog 143).
    That is a change to an invariant somebody wrote down on purpose, so it is stated here
    rather than left to be inferred.

    `rome.data.DataManager._add_record` REJECTS a duplicate rather than updating it
    (`data.py:172-174`), so a record the trainer has already taken keeps the cluster id it was
    first given, forever. The controller re-groups the whole label store before each round --
    it has to, because a cluster id is content-addressed over its own members and a
    single-linkage component changes as designs are added -- and without this rebuild that
    re-grouping would reach the round's NEW rows only. The round would then split over a
    mixture of two groupings in which one molecule holds two ids, and `holdout_indices` does
    not refuse that: it splits on it, and the leakage is invisible in the reported numbers.

    `clear()` then `add_training_batch(all_rows())`, and the order matters only in that there
    is no window where the manager holds a half corpus a trainer could read: this runs between
    rounds, on the same process that starts them.

    **`take`/`commit` stay and still buy their stated property.** They are what track what is
    NEW -- the `owed`/`added` accounting, and a crashed round replaying as a no-op -- and
    `pump` is still what moves a label from owed to consumed. What no longer depends on them
    is the trainer's corpus. A happy side effect: a round now survives a restart, because the
    accumulated corpus lived in a per-run Dragon ddict with no restore path while `consumed/`
    persisted on disk, so labels bought in one job were unusable in the next.
    """
    manager = surrogate.manager
    rows = surrogate.corpus.all_rows()
    removed = manager.data.clear()
    accepted = manager.add_training_batch(list(rows))
    print(f"[ASD] {surrogate.model_id}: rebuilt corpus from the label store -- "
          f"{len(rows)} row(s) in the store, {removed} dropped, {len(accepted)} accepted",
          flush=True)
    return {"model_id": surrogate.model_id, "store_rows": len(rows),
            "dropped": removed, "accepted": len(accepted)}


def report(surrogates: List[Surrogate]) -> str:
    lines = []
    for s in surrogates:
        manager = s.manager
        lines.append(
            f"  {s.model_id}: corpus {manager.data.total_count}, "
            f"{manager.trainer.rounds_completed} round(s), "
            f"published v{s.recorder.version}"
            + (f" -> {os.path.basename(s.recorder.artifact)}" if s.recorder.artifact else "")
        )
    return "\n".join(lines)


# ── main ──────────────────────────────────────────────────────────────────────


async def asd_surrogates_rome(settings: Optional[Settings] = None) -> List[Surrogate]:
    """Bring the three surrogates up over one engine, pump labels into them, wind down."""
    import logging  # noqa: PLC0415

    import rhapsody  # noqa: PLC0415
    from radical.asyncflow import WorkflowEngine  # noqa: PLC0415
    from rhapsody.backends import DragonExecutionBackend  # noqa: PLC0415

    rhapsody.enable_logging(level=logging.INFO)
    settings = settings or Settings.from_env()

    backend = await DragonExecutionBackend()
    policy, why = resource_policy(backend)
    print(f"[ASD] placement: {why}", flush=True)

    # The one engine, built once, with the policy if there is one. CON-1 lives on this line:
    # every manager below is handed `flow`, so none of them builds a second.
    kwargs: Dict[str, Any] = {"backend": backend}
    if policy is not None:
        kwargs["policy"] = policy
    flow = await WorkflowEngine.create(**kwargs)

    surrogates = build_surrogates(flow, settings)
    for surrogate in surrogates:
        await surrogate.manager.start()
    print(f"[ASD] {len(surrogates)} surrogate(s) up; labels from {settings.label_root}",
          flush=True)

    deadline = time.monotonic() + settings.run_seconds if settings.run_seconds else None
    try:
        while True:
            for surrogate in surrogates:
                moved = pump(surrogate)
                if moved["owed"]:
                    print(f"[ASD] {moved['model_id']}: +{moved['added']} of "
                          f"{moved['owed']} owed", flush=True)
            if settings.stop_file and os.path.exists(settings.stop_file):
                print(f"[ASD] {settings.stop_file} exists; winding down", flush=True)
                break
            if deadline is not None and time.monotonic() >= deadline:
                print(f"[ASD] {settings.run_seconds}s elapsed; winding down", flush=True)
                break
            await asyncio.sleep(settings.poll_interval)
        print("[ASD] done:\n" + report(surrogates), flush=True)
    finally:
        for surrogate in surrogates:
            await surrogate.manager.stop()
        # The engine is this file's, so this file shuts it down -- no manager owns it, which
        # is the other half of handing every one of them the same `flow`.
        await flow.shutdown()
    return surrogates


def main() -> int:
    asyncio.run(asd_surrogates_rome())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
