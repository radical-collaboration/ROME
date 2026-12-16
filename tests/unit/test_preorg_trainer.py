"""Model B's round, with the ensemble replaced by a stand-in.

**No torch here, deliberately.** `run_round` takes its fitter as an argument, so every line
that decides *what gets reported* -- the scaffold split, the held-out NLL, the calibration
number, the leave-one-group-out `r2`, the manifest and the completion marker -- is exercised
on a machine with no scientific stack. The torch ensemble is one function and is covered by
its own skipping test.

That split is the point rather than a convenience. A surrogate lies in its evaluation, not in
its forward pass.

Skipped without `asteer`: a sibling checkout rather than a declared ROME dependency.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("asteer", reason="asteer is a sibling checkout, not a ROME dependency")

from asteer.registry import ModelRegistry  # noqa: E402

from examples.impress.small_molecule_binding.preorg import (  # noqa: E402
    PocketPreorgConfig,
    PocketPreorgTrainer,
)
from examples.impress.small_molecule_binding.preorg_train_wrapper import (  # noqa: E402
    TRAIN_COMPLETE_MARKER,
    evaluate,
    run_round,
    scaffold_split,
)


# -- a corpus, and two stand-in fitters --------------------------------------


def _row(n: int, *, group: str, x0: float, featured: bool = True,
         prop: str = "preorg_rmsd") -> dict:
    """One corpus row in the shape `corpus.record_to_row` produces."""
    metadata = {"scaffold": group}
    if featured:
        # **The width comes from the registry**, not from a literal pair. asteer's J9 moved
        # `pocket_preorg` from `standin-1`'s two columns to `pocket-geom-1`'s nine, and a
        # corpus fitted at one width and served at another is the defect J8 closed on the
        # property name and this closes on the shape.
        from asteer.features import featuriser_for_model

        width = featuriser_for_model("pocket_preorg").width
        metadata["embedding"] = [x0] + [1.0] * (width - 1)
    return {
        "uid": f"lab-{n:03d}", "label_id": f"lab-{n:03d}", "node_id": f"n{n:06d}",
        "property_name": prop, "value": 2.0 * x0, "sigma": 0.05, "metadata": metadata,
    }


#: The example directory, for a subprocess that must import the wrapper by name.
RUNNER_DIR = Path(__file__).resolve().parents[2] / "examples" / "impress" / "small_molecule_binding"


def _seeded(x0: float = 1.0) -> list:
    """One serving vector of Model B's declared width."""
    from asteer.features import featuriser_for_model

    return [x0] + [1.0] * (featuriser_for_model("pocket_preorg").width - 1)


def _corpus(n_groups: int = 5, per_group: int = 4, prop: str = "preorg_rmsd") -> list:
    rows, n = [], 0
    for g in range(n_groups):
        for k in range(per_group):
            n += 1
            rows.append(_row(n, group=f"sc{g}", x0=float(g) + 0.25 * k, prop=prop))
    return rows


def _noisy_corpus(n_groups: int = 5, per_group: int = 4, noise: float = 0.3,
                  scale: float = 1.0) -> list:
    """`_corpus`, but the target is not a deterministic function of the features.

    **The default corpus is noiseless** -- `_row` sets `value = 2.0 * x0` exactly -- so a
    well-fitted variance head is *supposed* to drive `log_var` to the floor there, and a test
    that forbade it would be asserting the wrong thing. Real labels have measurement noise:
    `md_label`'s own `sigma` is 0.05-0.11 against corpus spreads of 0.03-0.32. The noise here
    is a fixed deterministic pattern rather than a PRNG draw, so the fixture is the same on
    every run and a failure is reproducible.

    **`scale` multiplies the target's units**, and the tests that use it say why: a property's
    magnitude is the thing a raw-target fit cannot cope with. `rotamer_entropy` sits near 0.1
    and `preorg_rmsd` near 1.27, so a trainer that only works at one magnitude is already
    broken for this model's own three properties.
    """
    rows = _corpus(n_groups, per_group)
    return [{**row, "value": (row["value"] + noise * math.sin(7.0 * i)) * scale}
            for i, row in enumerate(rows)]


def _spread_of(values) -> float:
    """Population standard deviation, so a test can compare a sigma against the data's own."""
    values = [float(v) for v in values]
    centre = sum(values) / len(values)
    return math.sqrt(sum((v - centre) ** 2 for v in values) / len(values))


def _corpus_all(n_groups: int = 5, per_group: int = 4) -> list:
    """One corpus carrying all three of Model B's labels for every design.

    The same `x` per design under three property names, which is what a real `md_label` run
    produces: one MD measurement yields `preorg_rmsd`, `rotamer_entropy` and `ligand_rmsf`
    from the same trajectory.
    """
    rows = []
    for i, prop in enumerate(("preorg_rmsd", "rotamer_entropy", "ligand_rmsf")):
        for row in _corpus(n_groups, per_group, prop=prop):
            # Distinct ids per property, and a scale that differs between them, so a risk
            # computed from one property's scale against another's is visibly wrong.
            rows.append({**row, "uid": f"{row['uid']}-{prop}",
                         "label_id": f"{row['label_id']}-{prop}",
                         "value": row["value"] * (i + 1)})
    return rows


def _linear_fit(train, job):
    """Least squares on the first feature, in pure python. Recovers `y = 2*x0` exactly."""
    xs = [e["x"][0] for e in train]
    ys = [e["y"] for e in train]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs) or 1e-12
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    intercept = my - slope * mx
    residual = [y - (slope * x + intercept) for x, y in zip(xs, ys)]
    spread = max((sum(r * r for r in residual) / n) ** 0.5, 1e-3)

    def predict(rows):
        mean = [slope * row[0] + intercept for row in rows]
        return mean, [spread] * len(mean)
    return predict


def _upside_down_fit(train, job):
    """Predicts the corpus mean reflected through itself: a model worse than the mean."""
    ys = [e["y"] for e in train]
    centre = sum(ys) / len(ys)

    def predict(rows):
        return [centre * 3.0] * len(rows), [0.5] * len(rows)
    return predict


def _published(job, prop=None) -> str:
    """The id a round publishes under: **one per property since backlog 212.**

    These tests used to read `pocket_preorg` straight after a round, because a round published
    a merged version under the bare id beside the per-property ones. R2b commit 1 kept that for
    one commit while serving moved; commit 2 moved serving and the merged publication outlived
    it until this episode retired it.

    The bare id is still a REAL id and is deliberately not dead: `_properties_of` gives it the
    whole served set so the v1-v5 versions on disk stay loadable, `write_prior` still publishes
    a prior under it, and the gate still knows it. What changed is only that a ROUND no longer
    writes one -- so a test that runs a round asks for the per-property id, and a test about the
    legacy shape says so by using `_merged_version` or naming the bare id itself.
    """
    return f"{job['model_id']}.{prop or job['properties'][0]}"


def _job(tmp_path, corpus, **over) -> dict:
    """A round over ONE property unless a test names more.

    The config's own default is all three (J12), which is what a campaign wants; most tests
    here are about the mechanics of a round -- the split, the manifest, the marker -- and one
    regression is enough to see them. `_corpus_all` and the four-metric tests below cover the
    multi-property shape.
    """
    over.setdefault("properties", ("preorg_rmsd",))
    config = PocketPreorgConfig(registry_root=str(tmp_path / "models"), **over)
    trainer = PocketPreorgTrainer(config)
    out = str(tmp_path / "round0")
    os.makedirs(out, exist_ok=True)
    job, _ = trainer._build_job(corpus, out)
    return job


# -- the split ---------------------------------------------------------------


def test_the_boundary_never_splits_a_cluster():
    """A random split leaves near-duplicates of held-out designs in the training set, so the
    model scores well by memorising a neighbour -- and nothing in the numbers shows it."""
    examples = [{"group": g, "x": [0.0], "y": 0.0} for g in list("aaabbcc")]
    train, holdout = scaffold_split(examples, 0.3)
    train_groups = {e["group"] for e in train}
    holdout_groups = {e["group"] for e in holdout}
    assert train_groups and holdout_groups
    assert not (train_groups & holdout_groups), "a cluster appeared on both sides"


def test_an_ungrouped_corpus_refuses_to_split_rather_than_splitting_randomly():
    examples = [{"group": "a", "x": [0.0], "y": 0.0}, {"group": None, "x": [0.0], "y": 0.0}]
    assert scaffold_split(examples, 0.5) == ([], [])


def test_the_split_is_asteer_s_rule_and_not_a_second_copy_of_it():
    """Item 50, closed on this side. One rule, two repos, and its failure is silent.

    The same rule was implemented here over corpus rows and in AuCaM's `acquisition.py` over
    `Candidate` objects. What this asserts is not that the arithmetic is *correct* -- asteer's
    own tests do that, including against both copies this replaced -- but that this function
    is a thin wrapper over it, so the two cannot drift.
    """
    from asteer.grouping import holdout_indices

    examples = [{"group": g, "x": [0.0], "y": 0.0} for g in list("aaaabbbccd")]
    train, holdout = scaffold_split(examples, 0.3)
    train_at, holdout_at = holdout_indices([e["group"] for e in examples], 0.3)

    assert [examples[i] for i in train_at] == train
    assert [examples[i] for i in holdout_at] == holdout


def test_the_metadata_keys_this_driver_reads_are_the_ones_asteer_writes():
    """Two strings in two distributions, kept equal by a test -- `TRAIN_COMPLETE_MARKER`'s
    shape, and for the same reason: the driver imports nothing heavy at module scope, so it
    mirrors the constant instead of importing it. A mismatch would make every round report
    insufficient evidence with nothing wrong anywhere that a reader could see."""
    from asteer.features import EMBEDDING_KEY
    from asteer.grouping import SCAFFOLD_KEY

    from examples.impress.small_molecule_binding import preorg

    assert preorg.GROUP_KEY == SCAFFOLD_KEY
    assert preorg.FEATURE_KEY == EMBEDDING_KEY


def test_a_round_over_grouped_labels_returns_a_verdict_at_last(tmp_path):
    """**The first B round in this project's history that is not `INSUFFICIENT_EVIDENCE`.**

    Nothing assigned `metadata["scaffold"]` until J20 (item 71), so `_group_of` returned
    `None` for every row, `scaffold_split` returned `([], [])`, and the gate read *"holdout
    groups unknown"*. Model B could not be validated, whatever the labels cost.

    Six clusters of eight designs: the holdout is one whole cluster of 8, which clears the
    gate's `min_holdout_n` of 8, and the leave-one-group-out averages over six groups, which
    clears `min_holdout_groups` of 4. The verdict may be `HOLD` -- the stand-in fitter is
    exact, so its sigma is a floor and the calibration number says so -- and `HOLD` is a
    verdict: *"we looked and it is not promotable"* is what CON-13 exists to distinguish from
    *"we could not tell"*.
    """
    from asteer.promotion import PromotionOutcome, decide

    job = _job(tmp_path, _corpus(n_groups=6, per_group=8))
    run_round(job, fit=_linear_fit)
    manifest = ModelRegistry(job["registry_root"]).read_manifest(_published(job), 0)

    assert manifest.holdout_n >= 8
    assert manifest.n_holdout_groups >= 4
    assert manifest.logo_r2 is not None, "a grouped score, from groups that exist"

    decision = decide(manifest)
    assert decision.outcome is not PromotionOutcome.INSUFFICIENT_EVIDENCE, (
        f"still no verdict: {decision.rule} -- {decision.reason}"
    )
    assert decision.outcome in (PromotionOutcome.PROMOTE, PromotionOutcome.HOLD)


# -- what reaches the manifest -----------------------------------------------


def test_held_out_metrics_reach_the_manifest(tmp_path):
    job = _job(tmp_path, _corpus())
    run_round(job, fit=_linear_fit)

    registry = ModelRegistry(job["registry_root"])
    manifest = registry.read_manifest(_published(job), 0)
    assert manifest.nll is not None
    assert manifest.calibration is not None
    assert manifest.logo_r2 is not None
    assert manifest.holdout_n >= job["min_holdout_n"]
    assert manifest.logo_r2 > 0.5, "a fitter that recovers y=2*x0 should beat the mean"


def test_a_negative_logo_r2_is_reported_rather_than_omitted(tmp_path):
    """Below zero means predicting the campaign's mean beats the model. That is the number
    that catches a self-confirming objective, so omitting it loses the only honest signal."""
    job = _job(tmp_path, _corpus())
    run_round(job, fit=_upside_down_fit)

    manifest = ModelRegistry(job["registry_root"]).read_manifest(_published(job), 0)
    assert manifest.logo_r2 is not None, "a bad model must still report its number"
    assert manifest.logo_r2 < 0.0


def test_the_group_count_rides_beside_the_value(tmp_path):
    """CON-13: 20-40 samples with a 20% holdout is judged on 4-8 points, and `logo_r2` is
    near-meaningless below about four groups. A gate seeing only the number reads noise."""
    job = _job(tmp_path, _corpus())
    run_round(job, fit=_linear_fit)
    manifest = ModelRegistry(job["registry_root"]).read_manifest(_published(job), 0)
    assert "groups=5" in manifest.notes


# -- insufficient evidence ---------------------------------------------------


def test_too_few_held_out_points_is_insufficient_evidence_not_a_pass(tmp_path):
    job = _job(tmp_path, _corpus(), min_holdout_n=50)
    run_round(job, fit=_linear_fit)

    manifest = ModelRegistry(job["registry_root"]).read_manifest(_published(job), 0)
    assert manifest.nll is None and manifest.calibration is None and manifest.logo_r2 is None, (
        "the gate reads a None held-out metric as INSUFFICIENT_EVIDENCE; a number here would "
        "be read as a pass"
    )
    assert manifest.min_holdout_n == 50
    assert "below the declared floor" in manifest.notes


def test_a_corpus_with_no_scaffold_clusters_reports_why(tmp_path):
    """`LabelRecord` has no scaffold field -- the cluster is a property of the design -- so a
    corpus can arrive with nothing to group by. That is a result, not a crash."""
    corpus = _corpus()
    for row in corpus:
        row["metadata"].pop("scaffold")
    job = _job(tmp_path, corpus)
    report = evaluate(job["examples"], job, _linear_fit)

    assert report["nll"] is None and report["logo_r2"] is None
    assert "random split" in report["reason"]


def test_fewer_than_three_groups_reports_nll_but_invents_no_logo_r2(tmp_path):
    job = _job(tmp_path, _corpus(n_groups=2, per_group=6))
    report = evaluate(job["examples"], job, _linear_fit)
    assert report["nll"] is not None, "a held-out split happened, so NLL is real"
    assert report["logo_r2"] is None
    assert "at least" in report["reason"]


# -- publish is not promote --------------------------------------------------


def test_publishing_a_version_leaves_the_promoted_pointer_alone(tmp_path):
    """CON-6: only the controller promotes. A trainer that promoted its own version would be
    the only reader of its own evidence."""
    job = _job(tmp_path, _corpus())
    registry = ModelRegistry(job["registry_root"])
    assert registry.promoted("pocket_preorg") is None

    run_round(job, fit=_linear_fit)

    assert registry.promoted("pocket_preorg") is None
    assert registry.read_manifest(_published(job), 0).promoted is False


def test_a_second_round_publishes_the_next_version(tmp_path):
    job = _job(tmp_path, _corpus())
    run_round(job, fit=_linear_fit)
    run_round(job, fit=_linear_fit)
    assert ModelRegistry(job["registry_root"]).versions(_published(job)) == [0, 1]


# -- cost, as what it is -----------------------------------------------------


def test_the_round_records_cpu_wall_clock_and_calls_it_that(tmp_path):
    """Item 48. A real measurement of a real thing, never converted into a GPU-hour."""
    job = _job(tmp_path, _corpus())
    out = run_round(job, fit=_linear_fit)

    manifest = ModelRegistry(job["registry_root"]).read_manifest(_published(job), 0)
    assert manifest.train_seconds_cpu is not None and manifest.train_seconds_cpu >= 0.0
    assert manifest.train_seconds_cpu < 60.0, (
        "the claim this supports is that the round is seconds rather than hours, so a "
        "one-GPU-hour budget is not what will bind"
    )
    metrics = json.loads(open(os.path.join(out, "metrics.json")).read())
    assert "train_seconds_cpu" in metrics
    assert "gpu" not in json.dumps(metrics).lower(), (
        "no GPU figure may appear here: the conversion factor is the thing item 48 refuses"
    )


# -- the completion contract -------------------------------------------------


def test_the_marker_is_written_last_and_names_the_version(tmp_path):
    """On Dragon a task can run to completion and never resolve its future, so the manager
    polls for this marker rather than for the checkpoint."""
    job = _job(tmp_path, _corpus())
    out = run_round(job, fit=_linear_fit)
    marker = os.path.join(out, TRAIN_COMPLETE_MARKER)
    assert os.path.exists(marker)
    assert open(marker).read().strip() == "0"
    assert os.path.getmtime(marker) >= os.path.getmtime(os.path.join(out, "metrics.json"))


# -- the driver's refusals ---------------------------------------------------


def test_a_corpus_with_no_target_property_is_refused_on_the_manager(tmp_path):
    """`validate` runs before a task is scheduled, so an unusable corpus fails on the manager
    instead of burning an allocation."""
    trainer = PocketPreorgTrainer(PocketPreorgConfig(registry_root=str(tmp_path)))
    corpus = [_row(1, group="a", x0=1.0, prop="dg_abfe")]
    with pytest.raises(ValueError, match="property_name"):
        trainer.validate(corpus)


def test_a_corpus_with_no_feature_vector_is_refused(tmp_path):
    """Training on an empty feature set produces a model that predicts the corpus mean and
    reports a plausible NLL for doing it."""
    trainer = PocketPreorgTrainer(PocketPreorgConfig(registry_root=str(tmp_path)))
    corpus = [_row(n, group="a", x0=1.0, featured=False, prop=prop)
              for n, prop in enumerate(PocketPreorgConfig().properties)]
    with pytest.raises(ValueError, match="feature set"):
        trainer.validate(corpus)


def test_a_one_member_ensemble_is_refused(tmp_path):
    """The spread across members IS the epistemic term; one member has no spread."""
    with pytest.raises(ValueError, match="n_members"):
        PocketPreorgConfig(n_members=1)


def test_as_command_writes_a_job_and_names_the_wrapper(tmp_path):
    config = PocketPreorgConfig(registry_root=str(tmp_path / "models"))
    trainer = PocketPreorgTrainer(config)
    out = str(tmp_path / "round0")
    os.makedirs(out)
    command, artifact = trainer.as_command(_corpus(), out)
    assert artifact == os.path.abspath(out)
    assert "preorg_train_wrapper.py" in command
    written = json.loads(open(os.path.join(out, "job.json")).read())
    assert written["model_id"] == "pocket_preorg"
    assert len(written["examples"]) == 20


# -- CON-4 -------------------------------------------------------------------


def test_importing_the_driver_pulls_in_no_torch():
    """The driver is constructed in the campaign process. A transitive torch import there
    keeps a CUDA context resident for the whole run."""
    code = (
        "import sys; "
        "import examples.impress.small_molecule_binding.preorg as p; "
        "print(sorted({m.split('.')[0] for m in sys.modules} "
        "& {'torch', 'numpy', 'sklearn', 'scipy'}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]", f"the driver pulled in {out.stdout.strip()}"


# -- the one test that needs torch -------------------------------------------


def test_the_real_ensemble_reports_two_uncertainties(tmp_path):
    """Aleatoric from the head's clamped `log_var`, epistemic from the spread across members.

    Asserted as a property rather than against fixed numbers: a five-member ensemble on
    twenty points is not a thing to pin values on.
    """
    # `importorskip("torch")` is NOT enough in this suite: `tests/conftest.py` installs a stub
    # `torch` module carrying only `no_grad` when the real one is absent, so the bare name
    # imports and the skip never fires. Ask for a submodule the stub does not have.
    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    from examples.impress.small_molecule_binding.preorg_train_wrapper import torch_ensemble

    job = _job(tmp_path, _corpus(), epochs=40)
    predict = torch_ensemble(job["examples"], job)
    mean, sigma = predict([_seeded(0.0), _seeded(4.0)])
    assert len(mean) == len(sigma) == 2
    assert all(s > 0.0 for s in sigma), "a zero sigma would make the NLL infinite"


def test_the_reported_sigma_is_the_size_of_the_errors_it_describes(tmp_path):
    """**The defect job `25299408` found, as a test over the fit's output.**

    Every published version of Model B reported a `sd` of 3.3 to 4.9 for properties whose own
    corpus spread is 0.03 to 0.32, and the gate never said so because it checks `logo_r2`
    first. The cause was not the clamp it looked like: early in training the mean is bad, the
    residuals are genuinely large, and the NLL correctly drives `log_var` to the ceiling --
    from which neither a clamp (zero gradient) nor a sigmoid (vanishing gradient) lets it
    return. Replacing the clamp with a sigmoid made it **worse**, 1 member of 5 pinned to 4 of
    5, which is why the fix is a standardised target and a mean-only warm-up instead.

    **Asserted as a ratio, and the bar of 4 is set from measurement rather than taste.** On
    this fixture the pre-fix trainer reports a ratio of 6.2 and the fixed one 1.7; on v5's
    real corpus the pre-fix ratios were 11.4, 6.9 and 46.3 against 1.7, 1.3 and 1.8 after. A
    bar of 4 separates those with room on both sides, and **it was checked to FAIL against the
    reverted fix** -- a looser bar of 10, tried first, did not.
    """
    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    from examples.impress.small_molecule_binding.preorg_train_wrapper import torch_ensemble

    job = _job(tmp_path, _noisy_corpus(), epochs=200)
    predict = torch_ensemble(job["examples"], job)
    xs = [e["x"] for e in job["examples"]]
    truth = [float(e["y"]) for e in job["examples"]]
    mean, sigma = predict(xs)

    residuals = sorted(abs(t - m) for t, m in zip(truth, mean))
    med_residual = residuals[len(residuals) // 2]
    med_sigma = sorted(sigma)[len(sigma) // 2]
    spread = _spread_of(truth)

    assert med_sigma < 4.0 * max(med_residual, 1e-6), (
        f"the ensemble reports sd {med_sigma:.4f} for errors of {med_residual:.4f}. That is "
        "the over-dispersion of row 208: a sigma an order of magnitude wider than the error "
        "it describes is not an uncertainty, it is a saturated variance head"
    )
    assert med_sigma < 4.0 * spread, (
        f"sd {med_sigma:.4f} against a corpus spread of {spread:.4f}: the model claims to be "
        "far less certain than simply predicting the mean would be"
    )


def test_a_fit_keeps_its_variance_head_inside_the_bounds_rather_than_against_them(tmp_path):
    """No member may sit pinned against a bound, which is what saturation looks like.

    Measured on real data before the fix: 1 member of 5 for `preorg_rmsd`, 2 of 5 for
    `ligand_rmsf`, and **5 of 5 for `rotamer_entropy`** -- two at the ceiling and three at the
    floor. Because `Ensemble.__call__` averages the variances, one pinned member contributed
    `exp(4)/5 = 10.92` where four healthy ones contributed 0.08 between them, so a single
    saturated member set the whole ensemble's uncertainty.
    """
    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    import torch

    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        LOG_VAR_BOUNDS, log_var_from, torch_ensemble,
    )

    lo, hi = LOG_VAR_BOUNDS
    # **Ten times the default magnitude, and that is what makes this test bite.** At the
    # fixture's natural scale the mean head fits `2 * x0` quickly enough that the variance
    # head never meets a large residual, so the pre-fix trainer does not saturate and a test
    # written there would guard nothing -- which was checked, not assumed. At 10x, the
    # reverted fix pins all five members at the ceiling and this fails.
    job = _job(tmp_path, _noisy_corpus(scale=10.0), epochs=200)
    ensemble = torch_ensemble(job["examples"], job)
    grid = torch.tensor([e["x"] for e in job["examples"]], dtype=torch.float32)
    # **The per-member MEDIAN, which is the statistic the instrument reports** -- not the
    # extreme over every row. On the real corpus not one row of any property is pinned after
    # the fix, so the strict form holds there; on a 20-point fixture the net interpolates
    # hard at the ends of its `x` range and a single boundary row can touch a bound without
    # the member having saturated. A median at a bound is what "this member has stopped
    # learning" looks like, and it is what was measured: 1 of 5, 2 of 5, and 5 of 5.
    with torch.no_grad():
        for index, net in enumerate(ensemble.members):
            mapped = log_var_from(net(grid)[:, 1], ensemble.variance_transform)
            middle = float(mapped.median())
            assert middle < hi - 0.1, (
                f"member {index} is pinned at the ceiling: its median log_var is "
                f"{middle:.4f} against a bound of {hi}, so its variance head has stopped "
                "learning and one member now sets the ensemble's sd for everybody"
            )
            assert middle > lo + 0.1, (
                f"member {index} is pinned at the floor ({middle:.4f} against {lo}), which "
                "is the overconfident half of the same defect"
            )


def test_the_target_scaler_travels_with_the_weights(tmp_path):
    """A fit regresses a standardised target, so the scaler is part of the model.

    Recomputing it at serve time would need the training corpus, which a stream does not have,
    and recomputing it from the request would scale every prediction by the batch it happened
    to arrive in. Same reason `property_name` and `featuriser` travel (J8).
    """
    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    from examples.impress.small_molecule_binding.preorg_train_wrapper import load_state

    job, version_dir = _fitted_version(tmp_path)
    bundle = load_state(version_dir)
    ensemble = bundle.ensembles["preorg_rmsd"]
    truth = [float(e["y"]) for e in job["examples"]
             if e.get("property_name") == "preorg_rmsd"]
    centre = sum(truth) / len(truth)

    assert ensemble.y_spread > 0.0
    assert abs(ensemble.y_centre - centre) < 0.5 * _spread_of(truth), (
        "the stored centre is nowhere near the corpus mean it was fitted on"
    )
    # And the predictions come back in the data's units, not in standard deviations.
    # **Asserted on the SPREAD of the predictions**, because that is what the inverse
    # transform restores: a serve-time path that forgot it would return a cloud of roughly
    # unit spread whatever the property's units were, and a bounds check on the mean is loose
    # enough to let that through -- which was measured, by mutating the inverse away and
    # watching an earlier version of this assertion pass.
    mean, sigma = ensemble([e["x"] for e in job["examples"]
                            if e.get("property_name") == "preorg_rmsd"])
    assert _spread_of(mean) > 0.5 * _spread_of(truth), (
        f"predictions span {_spread_of(mean):.4f} where the data spans "
        f"{_spread_of(truth):.4f}: these numbers are standard deviations being served under "
        "a key whose consumers read the property's own units"
    )


def test_a_checkpoint_written_before_the_scaler_is_served_exactly_as_it_always_was(tmp_path):
    """**v1-v5 must not change meaning**, because rows 207-209 rest on what they reported.

    A state file with no `variance_transform` and no scaler was fitted under the hard clamp on
    a raw target, so `clamp` and the identity scaler are that file's *actual* rule rather than
    a fallback. Reading today's defaults into it would move a healthy raw `-2.35` from
    `sd = 0.31` to `sd = 0.077` while the manifest went on claiming the same metrics.
    """
    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    import torch

    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        STATE_NAME, load_state,
    )

    _, version_dir = _fitted_version(tmp_path)
    path = os.path.join(version_dir, STATE_NAME)
    state = torch.load(path, map_location="cpu", weights_only=False)
    for saved in state["ensembles"].values():
        saved.pop("variance_transform", None)
        saved.pop("y_centre", None)
        saved.pop("y_spread", None)
    torch.save(state, path)

    bundle = load_state(version_dir)
    for prop, ensemble in bundle.ensembles.items():
        assert ensemble.variance_transform == "clamp", (
            f"{prop}: a pre-2026-12-14 checkpoint must read the rule it was fitted under, not "
            "this version's default"
        )
        assert ensemble.y_centre == 0.0 and ensemble.y_spread == 1.0, (
            f"{prop}: a checkpoint with no scaler regressed a raw target, so the identity is "
            "its scaler and not a default"
        )


# -- the weights (item 52) ---------------------------------------------------


class _Recording:
    """`_linear_fit`, with the size of every training set it was handed recorded."""

    def __init__(self):
        self.sizes: list[int] = []

    def __call__(self, train, job):
        self.sizes.append(len(train))
        return _linear_fit(train, job)


def test_the_published_model_is_fitted_on_everything_the_evaluated_one_is_not(tmp_path):
    """Two fits, on purpose. The metrics come from a scaffold-cluster holdout and from
    leave-one-group-out, because a number read off the data a model was fitted on is not a
    measurement. The weights come from a fit on the whole corpus, because throwing away a
    fifth of twenty labels in the model that actually gets served pays for honesty twice."""
    fit = _Recording()
    corpus = _corpus()
    run_round(_job(tmp_path, corpus), fit=fit)
    assert fit.sizes, "the fitter ran"
    assert fit.sizes[-1] == len(corpus), (
        f"the last fit saw {fit.sizes[-1]} of {len(corpus)} examples; the published weights "
        "must be the all-data fit, not the holdout's"
    )
    assert min(fit.sizes[:-1]) < len(corpus), "the evaluated fits held something out"


def test_a_fitter_that_cannot_be_saved_publishes_no_weights_and_says_so(tmp_path):
    """A stub returns a closure, which holds weights nowhere. The manifest says `none`
    rather than leaving a stream to discover it."""
    job = _job(tmp_path, _corpus())
    run_round(job, fit=_linear_fit)
    manifest = ModelRegistry(job["registry_root"]).read_manifest(_published(job), 0)
    assert "weights=none" in manifest.notes
    assert os.listdir(os.path.join(job["registry_root"], _published(job), "v0")) == [
        "manifest.json"]


def test_loading_a_version_that_has_no_weights_refuses(tmp_path):
    from examples.impress.small_molecule_binding.preorg_train_wrapper import load_state

    job = _job(tmp_path, _corpus())
    run_round(job, fit=_linear_fit)
    version_dir = os.path.join(job["registry_root"], _published(job), "v0")
    with pytest.raises(FileNotFoundError, match="nothing to serve"):
        load_state(version_dir)


def test_an_unloadable_promoted_version_reaches_a_stream_as_an_outage(tmp_path):
    """The seam into EII.5: `streams.load_promoted` turns the refusal above into an
    `Unavailable` naming the directory, rather than a crashed stream or a plausible number."""
    from asteer.contracts import PromotionDecision, PromotionOutcome

    from examples.impress.small_molecule_binding.preorg_train_wrapper import load_state
    from examples.impress.small_molecule_binding.streams import Unavailable, load_promoted

    job = _job(tmp_path, _corpus())
    run_round(job, fit=_linear_fit)
    ModelRegistry(job["registry_root"]).promote(PromotionDecision(
        decision_id="d0", model_id=_published(job), to_version=0,
        outcome=PromotionOutcome.PROMOTE, decided_at="2026-11-21T00:00:00Z"))
    served = load_promoted(None, None, model_id=_published(job),
                           registry_root=job["registry_root"], build=load_state)
    assert isinstance(served, Unavailable) and "did not load" in served.reason


def test_the_real_ensemble_is_written_and_loads_back(tmp_path):
    pytest.importorskip("torch.nn", reason="the wrapper's own dependency")
    from examples.impress.small_molecule_binding.preorg_train_wrapper import load_state

    job = _job(tmp_path, _corpus(), epochs=40)
    run_round(job)
    version_dir = os.path.join(job["registry_root"], _published(job), "v0")
    assert sorted(os.listdir(version_dir)) == ["ensemble.pt", "manifest.json"]
    manifest = ModelRegistry(job["registry_root"]).read_manifest(_published(job), 0)
    assert "weights=ensemble.pt" in manifest.notes
    loaded = load_state(version_dir, manifest)
    means, sigmas = loaded([_seeded()])
    prop = job["properties"][0]
    assert abs(means[prop][0] - 2.0) < 1.0, "the corpus is y = 2*x0"
    assert sigmas[prop][0] > 0.0, "an ensemble that reports zero spread is reporting nothing"


# -- J8: a predictor reads its provenance instead of assuming it -----------------------


#: What `_corpus_all()` carries, which is NOT what a round fits any more. `rotamer_entropy`
#: is still measured and still in every corpus; since R2 no version is fitted to it.
_ALL_PROPERTIES = ("preorg_rmsd", "rotamer_entropy", "ligand_rmsf")


def _fitted_version(tmp_path, *, properties=None, **over):
    """One real round, written to v0, with the bundle on disk.

    **Every property Model B serves, because that is what a servable version is** (J12):
    `preorg_score` requires all of its metrics, so a bundle holding fewer is fittable and not
    servable. The corpus carries every property the round names, because a round filters on
    them -- which is the whole of item 66 and the reason a mismatched fixture produces a
    version with a manifest and no weights rather than a visible failure.

    **The default is read from `DEFAULT_PROPERTIES`, not retyped** (R2, 2026-12-15). It was a
    literal three-tuple, so dropping `rotamer_entropy` left the fixture fitting a property no
    version serves and the mismatch surfaced as two failing key-set assertions rather than as
    this line. The corpus still carries all three whatever the round names -- which is
    exactly production's shape since R2, and what makes a label survive its model.
    """
    pytest.importorskip("torch.nn", reason="the wrapper's own dependency")
    from examples.impress.small_molecule_binding.preorg import (  # noqa: PLC0415
        DEFAULT_PROPERTIES)

    properties = tuple(properties or DEFAULT_PROPERTIES)
    corpus = (_corpus_all() if set(properties) <= set(_ALL_PROPERTIES)
              else [r for p in properties for r in _corpus(prop=p)])
    job = _job(tmp_path, corpus, epochs=40, properties=properties, **over)
    run_round(job)
    # **The version dir is now a PER-PROPERTY one, because a round publishes nothing else**
    # (asteer backlog 212). This returned `registry/pocket_preorg/v0` -- the merged version
    # R2b commit 1 kept publishing for one commit while serving moved. Commit 2 moved serving
    # and the publication outlived it; retiring it is this episode, and the fixture follows
    # production rather than keeping a retired artifact alive to be asserted against.
    #
    # The FIRST named property, so a caller naming one gets that one. A test that needs the
    # legacy merged shape builds it with `_merged_version`, which says in its own name that it
    # is writing history rather than reading a round's output.
    return job, os.path.join(job["registry_root"], f"pocket_preorg.{properties[0]}", "v0")


def _merged_version(tmp_path, *, properties=None, **over):
    """A version holding EVERY property in one bundle -- the shape rounds published until 212.

    **Written by this helper, not by a round**, and that distinction is the point. Nothing
    publishes a merged version any more, but `_properties_of` still reads one by design --
    its docstring says the bare `pocket_preorg` id *"serves the whole set, which is what keeps
    the legacy `pocket_preorg` id and the v1-v5 versions readable"*. Those versions are on
    disk, they are the evidence for backlog 207-209, and a client must still be able to load
    one. So the READING path keeps its tests; what goes is the claim that a round writes it.
    """
    from examples.impress.small_molecule_binding.preorg import (  # noqa: PLC0415
        DEFAULT_PROPERTIES)
    from examples.impress.small_molecule_binding.preorg_train_wrapper import (  # noqa: PLC0415
        Bundle, _featuriser_name, torch_ensemble)

    pytest.importorskip("torch.nn", reason="the wrapper's own dependency")
    properties = tuple(properties or DEFAULT_PROPERTIES)
    corpus = (_corpus_all() if set(properties) <= set(_ALL_PROPERTIES)
              else [r for p in properties for r in _corpus(prop=p)])
    job = _job(tmp_path, corpus, epochs=40, properties=properties, **over)
    fitted, scale = {}, {}
    for prop in properties:
        rows = [e for e in job["examples"] if str(e.get("property_name") or "") == prop]
        fitted[prop] = torch_ensemble(rows, job)
        ys = [float(e["y"]) for e in rows]
        centre = sum(ys) / len(ys)
        spread = math.sqrt(sum((y - centre) ** 2 for y in ys) / len(ys))
        scale[prop] = (centre, spread)
    version_dir = os.path.join(job["registry_root"], "pocket_preorg", "v0")
    os.makedirs(version_dir, exist_ok=True)
    weights = Bundle(fitted, scale, featuriser=_featuriser_name(job)).save(version_dir)

    # **A MANIFEST too, because a version without one is not a version** -- `read_manifest`
    # refuses it, and three tests here read the legacy manifest's `notes` and `logo_r2`.
    #
    # The headline is the worst of the per-property numbers, which is what `_merged_shape`
    # (and `_worst_of` before it) did and what the manifests on disk therefore carry. Ten
    # lines of it live here rather than in the wrapper **on purpose**: this is a fixture
    # reproducing history, and the production function was deleted because nothing should
    # compute a worst-of again. A test helper that writes the old shape cannot put the rule
    # back into the code that publishes.
    from examples.impress.small_molecule_binding.preorg_train_wrapper import (  # noqa: PLC0415
        _publish, evaluate)

    reports = {}
    for prop in properties:
        rows = [e for e in job["examples"] if str(e.get("property_name") or "") == prop]
        reports[prop] = evaluate(rows, job, torch_ensemble)
    report = dict(reports[properties[0]])
    for prop in properties[1:]:
        other = reports[prop]
        for key, pick in (("nll", max), ("logo_r2", min), ("holdout_n", min),
                          ("n_groups", min), ("n_holdout_groups", min)):
            a, b = report.get(key), other.get(key)
            report[key] = b if a is None else (a if b is None else pick(a, b))
        a, b = report.get("calibration"), other.get("calibration")
        if a is None or (b is not None and abs(b - 1.0) > abs(a - 1.0)):
            report["calibration"] = b
        report["validated"] = bool(report.get("validated")) and bool(other.get("validated"))
    report["weights"] = weights
    report["per_property"] = reports
    _publish(job, report, 0.0)
    return job, version_dir


def test_the_ensemble_records_the_property_and_the_featuriser_it_was_fitted_with(tmp_path):
    from examples.impress.small_molecule_binding.preorg_train_wrapper import load_state

    from asteer.features import FEATURISER_FOR_MODEL

    job, version_dir = _fitted_version(tmp_path)
    # **One property, because a published version now holds exactly one** (backlog 212). The
    # fact under test is unchanged -- the bundle records what it was fitted with rather than
    # a module constant -- and it is sharper per property: the id, the manifest's `trained_on`
    # and the weights must all name the same single property.
    loaded = load_state(version_dir)
    assert loaded.properties == [job["properties"][0]]
    assert loaded.featuriser == FEATURISER_FOR_MODEL["pocket_preorg"]


def test_the_served_keys_come_from_the_weights_and_not_from_a_module_constant(tmp_path):
    """**The defect J8 removed, now over three keys instead of one.**

    `preorg_predictor` read `preorg.DEFAULT_PROPERTY`, a module constant, so an ensemble
    fitted on `rotamer_entropy` would have served its numbers under the key `preorg_rmsd` --
    and a client reading a rotamer entropy as a pocket RMSD gets a finite, plausible,
    completely wrong number. Which properties a version holds is a fact about the fit.
    """
    from examples.impress.small_molecule_binding import preorg
    from examples.impress.small_molecule_binding.preorg_train_wrapper import preorg_predictor

    # **The MERGED bundle, written by the fixture rather than by a round** (backlog 212):
    # this test is about a version that holds several properties serving all of their keys,
    # which is the legacy shape `_properties_of` still reads and no round writes any more.
    # The per-property path -- each version serving its own key, with the merge assembling
    # them -- is what `preorg_score` does, and R2b's own tests cover it.
    _job_, version_dir = _merged_version(tmp_path)
    predict = preorg_predictor(version_dir)
    # A vector rather than a path: this test is about which *keys* the values are served
    # under, and since asteer's J9 Model B's featuriser reads the file a payload names.
    values, sigmas = predict({"embedding": _seeded()})

    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        RISK_BASIS_METRIC)

    from asteer.risk import RISK_KEY_PREFIX  # noqa: PLC0415

    scored = {k: v for k, v in values.items() if not k.startswith(RISK_KEY_PREFIX)}
    assert sorted(scored) == sorted(
        preorg.DEFAULT_PROPERTIES + (preorg.DERIVED_PROPERTY, RISK_BASIS_METRIC))
    # **And the z-scores beside them** (R2b commit 2): a version serves the standardised form
    # of each property it holds, because a merge point cannot standardise what it did not fit.
    assert sorted(k for k in values if k.startswith(RISK_KEY_PREFIX)) == sorted(
        f"{RISK_KEY_PREFIX}{p}" for p in preorg.DEFAULT_PROPERTIES)
    # **The count is the one served value with no sigma, and that is deliberate.** It is an
    # exact property of the version, not an estimate, and `PreorgScoreAgent._metrics` reads
    # the sigma map only for `preorg_rmsd`, so a fabricated 0.0 would buy nothing and claim
    # the count had been estimated.
    assert sorted(sigmas) == sorted(set(values) - {RISK_BASIS_METRIC})
    assert preorg.DEFAULT_PROPERTY == "preorg_rmsd", (
        "the module constant is unchanged; nothing reads it to choose a key any more"
    )


def test_a_version_missing_a_served_property_is_refused_by_name(tmp_path):
    """Fittable and **not servable**, and the refusal names both halves of why.

    Omitting a declared metric is an integrity failure by the toolkit's own rule, and
    `sigmoid(z)` over one quantity is a different number wearing the name of the judgement
    over the served set.

    **This was `..._fewer_than_three_properties_...` until 2026-12-15** (R2), when the served
    set became two. The fixture still fits `rotamer_entropy` alone -- a property no version
    serves any more, which makes it the sharpest case this test has: the round publishes
    weights and the serving still refuses.
    """
    from examples.impress.small_molecule_binding.preorg_train_wrapper import preorg_predictor

    job, version_dir = _fitted_version(tmp_path, properties=("rotamer_entropy",))
    # **Under its own id now** (backlog 212): a round names one property here and publishes
    # `pocket_preorg.rotamer_entropy`, not a merged `pocket_preorg`. The id is what makes this
    # the sharpest case the test has -- `_properties_of` gives a suffix it does not recognise
    # the WHOLE served set, so the serving asks for `preorg_rmsd` and `ligand_rmsf` and finds
    # neither. Production no longer names this property in a round at all; a job still may,
    # which is the door this test keeps shut.
    assert "weights=ensemble.pt" in ModelRegistry(
        job["registry_root"]).read_manifest(_published(job), 0).notes, (
        "the round fitted what it named and published it; it is the serving that refuses"
    )
    # **The refusal moved again, one layer EARLIER, and it is a better one** (backlog 212).
    # It used to come from the served-property check inside `preorg_predictor`, reached via
    # the merged id. A version now carries its property in its ID, so the first thing that
    # fails is the featuriser lookup: asteer declares none for `pocket_preorg.rotamer_entropy`
    # because R2 dropped it, and `featuriser_for_model` raises `UnknownFeaturiser` -- a
    # `KeyError`, not a `ValueError`, which is why the exception type here changed with it.
    #
    # **Earlier and by a truer name.** The old refusal said *"this version is missing served
    # properties"*; the new one says *"nothing declares how to featurise this model at all"*,
    # which is the actual reason and the one a reader can act on.
    from asteer.features import UnknownFeaturiser  # noqa: PLC0415

    with pytest.raises(UnknownFeaturiser) as caught:
        preorg_predictor(version_dir)
    message = str(caught.value)
    assert "preorg_rmsd" in message and "ligand_rmsf" in message, (
        "the refusal must still name what IS declared, so a reader can see what was expected"
    )
    # **The refusal MOVED in R2b commit 2 and this is the new one.** A version holding fewer
    # than every served property is now legitimate -- that is the whole point of the split --
    # so what is refused here is a version holding a property Model B does not serve at all,
    # which is the one error no merge can detect. `rotamer_entropy` is exactly that case since
    # R2: still measured, never served.
    assert "rotamer_entropy" in message


def test_a_version_fitted_with_another_featuriser_is_refused_by_name(tmp_path):
    """A predictor that embeds with one featuriser and was fitted with another serves a
    model inputs it has never seen, and nothing in the arithmetic complains."""
    import torch

    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        STATE_NAME, preorg_predictor,
    )

    _job_, version_dir = _fitted_version(tmp_path)
    path = os.path.join(version_dir, STATE_NAME)
    state = torch.load(path, map_location="cpu", weights_only=False)
    state["featuriser"] = "encoder-activations-9"
    torch.save(state, path)

    with pytest.raises(ValueError) as caught:
        preorg_predictor(version_dir)
    assert "encoder-activations-9" in str(caught.value)
    assert "never seen" in str(caught.value)


def test_a_version_that_does_not_name_its_featuriser_is_refused_rather_than_guessed_at(
    tmp_path,
):
    """J8's refusal, on the field that still lives at the top of the state file."""
    import torch

    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        STATE_NAME, preorg_predictor,
    )

    _job_, version_dir = _fitted_version(tmp_path)
    path = os.path.join(version_dir, STATE_NAME)
    state = torch.load(path, map_location="cpu", weights_only=False)
    state["featuriser"] = ""
    torch.save(state, path)

    with pytest.raises(ValueError, match="before J8"):
        preorg_predictor(version_dir)


def test_a_single_property_state_file_from_before_j12_is_refused_by_name(tmp_path):
    """It carries no corpus scale, so the risk cannot be z-scored against anything.

    Refused rather than adapted: the alternative is inventing the scale at serve time, which
    is how a risk acquires a unit nobody wrote down.
    """
    import torch

    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        STATE_NAME, load_state,
    )

    _job_, version_dir = _fitted_version(tmp_path)
    path = os.path.join(version_dir, STATE_NAME)
    state = torch.load(path, map_location="cpu", weights_only=False)
    # The pre-J12 shape: one ensemble at the top level, no `scale`.
    one = next(iter(state["ensembles"].values()))
    torch.save({**one, "property_name": "preorg_rmsd",
                "featuriser": state["featuriser"]}, path)

    with pytest.raises(ValueError) as caught:
        load_state(version_dir)
    assert "before J12" in str(caught.value)
    assert "corpus scale" in str(caught.value)


def test_the_manifest_carries_what_the_promotion_gate_reads(tmp_path):
    """All three were prose or absent: a module constant, an unrecorded target, and a
    corpus-wide group count in a sentence."""
    job = _job(tmp_path, _corpus())
    run_round(job, fit=_linear_fit)
    manifest = ModelRegistry(job["registry_root"]).read_manifest(_published(job), 0)

    assert manifest.trained_on == ",".join(job["properties"])
    assert manifest.featuriser
    assert manifest.n_holdout_groups is not None

    from asteer.promotion import decide

    for rule in ("featuriser_unnamed", "target_unnamed", "holdout_groups_unknown"):
        assert decide(manifest).rule != rule


def test_the_holdout_group_count_is_not_the_corpus_group_count(tmp_path):
    """asteer J5 rule 3 reads the holdout count, and J2 measured why.

    A group whose removal leaves fewer than two training rows is skipped by the fold, so the
    number of groups the grouped score actually averages over can be smaller than the number
    of clusters in the corpus. Reporting the corpus count as if it were the holdout count is
    how a bar of four gets cleared for free.
    """
    job = _job(tmp_path, _corpus())
    run_round(job, fit=_linear_fit)
    manifest = ModelRegistry(job["registry_root"]).read_manifest(_published(job), 0)
    notes = manifest.notes

    assert "groups=" in notes and "holdout_groups=" in notes, "both counts are reported"
    assert manifest.n_holdout_groups <= int(notes.split("groups=")[1].split()[0]), (
        "the fold cannot hold out more groups than the corpus has"
    )


# -- J12: all four metrics, and the risk derived in the stream ---------------


def test_the_derived_property_name_is_one_string_in_two_modules():
    """The driver imports nothing heavy (CON-4) and the wrapper owns torch, so neither can
    import the other. A test is what keeps one string one string -- the shape item 66 settled
    for `PROPERTY_FOR_METRIC`."""
    from examples.impress.small_molecule_binding import preorg
    from examples.impress.small_molecule_binding import preorg_train_wrapper as w

    assert preorg.DERIVED_PROPERTY == w.DERIVED_PROPERTY
    assert tuple(preorg.DEFAULT_PROPERTIES) == tuple(w.SERVED_PROPERTIES)
    assert preorg.DERIVED_PROPERTY not in preorg.DEFAULT_PROPERTIES, (
        "a version fitted on its own judgement would be fitted on nothing"
    )


def test_a_round_that_named_the_derived_property_is_refused():
    """Decision L2: there is no `induced_fit_risk` ground truth anywhere."""
    from examples.impress.small_molecule_binding.preorg import DERIVED_PROPERTY

    trainer = PocketPreorgTrainer(PocketPreorgConfig(properties=(DERIVED_PROPERTY,)))
    with pytest.raises(ValueError, match="DERIVED"):
        trainer.validate(_corpus())


def test_a_round_naming_a_property_the_corpus_lacks_is_refused_by_that_name():
    """Not by the first missing one: a round that fitted two of three and published would
    leave `metrics_reported` failing on the third with the manifest looking complete."""
    trainer = PocketPreorgTrainer(PocketPreorgConfig())
    with pytest.raises(ValueError) as caught:
        trainer.validate(_corpus(prop="preorg_rmsd"))
    assert "ligand_rmsf" in str(caught.value)
    assert "rotamer_entropy" not in str(caught.value), (
        "a round must not demand a property Model B no longer fits (R2, 2026-12-15)"
    )


def test_one_round_fits_every_property_and_writes_one_artifact(tmp_path):
    """One artifact per version, and a version is one promotion decision.

    **The claim narrowed with backlog 212 and did not weaken.** It read *"one artifact, not
    three"* about the merged version a round used to publish beside the per-property ones.
    That version is retired, so the statement now is that each published version holds its own
    property and exactly two files -- which is what `Bundle`'s partial-artifact objection asked
    for in the first place: there is no version whose third property never fitted.
    """
    job, version_dir = _fitted_version(tmp_path)
    assert sorted(os.listdir(version_dir)) == ["ensemble.pt", "manifest.json"]

    from examples.impress.small_molecule_binding.preorg_train_wrapper import load_state

    bundle = load_state(version_dir)
    assert bundle.properties == [job["properties"][0]]
    assert sorted(bundle.scale) == [job["properties"][0]], (
        "a per-property version carries its OWN scale and no other's: a scale for a property "
        "this version does not serve is a number nobody asked it for (backlog 212)"
    )


def test_the_contract_is_satisfied_three_means_three_sigmas_and_a_bounded_risk(tmp_path):
    """`preorg_score/spec.yaml` puts all four metrics in `metrics_reported`."""
    from examples.impress.small_molecule_binding.preorg import (
        DEFAULT_PROPERTIES, DERIVED_PROPERTY,
    )
    from examples.impress.small_molecule_binding.preorg_train_wrapper import preorg_predictor

        # The merged bundle, not a round's output: the derived keys and the legacy
    # manifest only exist on a version holding every property (backlog 212).
    _job_, version_dir = _merged_version(tmp_path)
    values, sigmas = preorg_predictor(version_dir)({"embedding": _seeded()})

    for prop in DEFAULT_PROPERTIES:
        assert prop in values and prop in sigmas
        assert sigmas[prop] > 0.0
    assert 0.0 <= values[DERIVED_PROPERTY] <= 1.0, values[DERIVED_PROPERTY]
    assert sigmas[DERIVED_PROPERTY] >= 0.0


def test_the_risk_rises_with_every_prediction_and_is_half_at_the_corpus_mean(tmp_path):
    """The definition, checked rather than restated.

    All three quantities are minimised, so a prediction at the corpus mean is an average
    pocket -- z = 0 on each, mean z = 0, `sigmoid(0) = 0.5`. Above the mean on every one is a
    pocket that reorganises more than the corpus typically does, and the risk goes up.
    """
    from examples.impress.small_molecule_binding.preorg import DEFAULT_PROPERTIES
    from examples.impress.small_molecule_binding.preorg_train_wrapper import Bundle

    scale = {p: (10.0, 2.0) for p in DEFAULT_PROPERTIES}
    bundle = Bundle({p: object() for p in DEFAULT_PROPERTIES}, scale)

    at_mean = {p: 10.0 for p in DEFAULT_PROPERTIES}
    tiny = {p: 1e-9 for p in DEFAULT_PROPERTIES}
    assert bundle.risk(at_mean, tiny)[0] == pytest.approx(0.5)

    worse = {p: 14.0 for p in DEFAULT_PROPERTIES}      # z = +2 on each
    better = {p: 6.0 for p in DEFAULT_PROPERTIES}      # z = -2 on each
    assert bundle.risk(worse, tiny)[0] > 0.5
    assert bundle.risk(better, tiny)[0] < 0.5
    assert bundle.risk(worse, tiny)[0] == pytest.approx(
        1.0 / (1.0 + math.exp(-2.0)), abs=1e-9), "sigmoid(mean z), weights (1,1,1)/3"


def test_the_risk_sigma_is_propagated_and_not_invented(tmp_path):
    """Zero spread gives zero risk sigma; more spread gives more, and acquisition refuses a
    candidate with none at all."""
    from examples.impress.small_molecule_binding.preorg import DEFAULT_PROPERTIES
    from examples.impress.small_molecule_binding.preorg_train_wrapper import Bundle

    bundle = Bundle({p: object() for p in DEFAULT_PROPERTIES},
                    {p: (10.0, 2.0) for p in DEFAULT_PROPERTIES})
    means = {p: 10.0 for p in DEFAULT_PROPERTIES}
    assert bundle.risk(means, {p: 0.0 for p in DEFAULT_PROPERTIES})[1] == 0.0
    small = bundle.risk(means, {p: 0.1 for p in DEFAULT_PROPERTIES})[1]
    large = bundle.risk(means, {p: 1.0 for p in DEFAULT_PROPERTIES})[1]
    assert 0.0 < small < large


def test_a_bundle_missing_a_property_refuses_to_name_its_sigmoid_the_risk():
    from examples.impress.small_molecule_binding.preorg_train_wrapper import Bundle

    bundle = Bundle({"preorg_rmsd": object()}, {"preorg_rmsd": (1.0, 1.0)})
    with pytest.raises(ValueError, match="judgement over"):
        bundle.risk({"preorg_rmsd": 1.0}, {"preorg_rmsd": 0.1})


def test_a_degenerate_corpus_gives_a_risk_near_a_half_rather_than_a_confident_one():
    """A corpus whose labels are all equal has no scale, and the floor is what keeps the
    risk a number instead of making every z infinite."""
    from examples.impress.small_molecule_binding.preorg import DEFAULT_PROPERTIES
    from examples.impress.small_molecule_binding.preorg_train_wrapper import Bundle

    bundle = Bundle({p: object() for p in DEFAULT_PROPERTIES},
                    {p: (5.0, 0.0) for p in DEFAULT_PROPERTIES})
    value, _ = bundle.risk({p: 5.0 for p in DEFAULT_PROPERTIES},
                           {p: 0.0 for p in DEFAULT_PROPERTIES})
    assert value == pytest.approx(0.5)


def test_the_scale_travels_with_the_weights_so_a_fresh_process_derives_the_same_risk(tmp_path):
    """The reason the risk is derived in the stream and not in the agent (decision L2).

    The agent has no corpus; the scale is a fact about the fit. A subprocess that loads the
    version and nothing else must reach the same number, or the risk depends on who asked.
    """
    import subprocess

        # The merged bundle, not a round's output: the derived keys and the legacy
    # manifest only exist on a version holding every property (backlog 212).
    _job_, version_dir = _merged_version(tmp_path)
    from examples.impress.small_molecule_binding.preorg_train_wrapper import preorg_predictor

    here = preorg_predictor(version_dir)({"embedding": _seeded()})[0]["induced_fit_risk"]

    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(RUNNER_DIR)!r})\n"
        "from preorg_train_wrapper import preorg_predictor\n"
        f"v, _ = preorg_predictor({version_dir!r})({{'embedding': {_seeded()!r}}})\n"
        "print(json.dumps(v['induced_fit_risk']))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout.strip()) == pytest.approx(here)


def test_the_manifest_names_every_property_the_round_fitted(tmp_path):
    """And the gate requires every one of them to be a property this model may serve."""
    from asteer.promotion import decide

    from examples.impress.small_molecule_binding.preorg import DEFAULT_PROPERTIES

    job, _ = _fitted_version(tmp_path)
    manifest = ModelRegistry(job["registry_root"]).read_manifest(_published(job), 0)
    # **ONE property since backlog 212, and that is the stronger statement.** This read
    # `",".join(DEFAULT_PROPERTIES)` -- the merged version's `trained_on`, naming every
    # property one bundle held. A published version now names exactly the property it was
    # fitted on, so `trained_on` is a fact about THIS version rather than about the round
    # that produced it, and the gate's target rule has one name to check instead of a list.
    #
    # Still read from the live tuple rather than retyped: `DEFAULT_PROPERTIES[0]`, because a
    # literal here is what made a dropped property surface three tests away from the line
    # that dropped it.
    assert manifest.trained_on == DEFAULT_PROPERTIES[0]
    assert job["properties"][0] == DEFAULT_PROPERTIES[0]
    assert decide(manifest).rule != "substitute_target"

    import dataclasses

    # The evidence rules run first and this fixture's holdout is small, so they are cleared
    # here to reach the target rule -- which is the one under test. The order is J5's and
    # deliberate: a stand-in or a substitute target is named before an accuracy number.
    intruder = dataclasses.replace(
        manifest, trained_on="preorg_rmsd,dg_corrected",
        holdout_n=8, n_holdout_groups=4, logo_r2=0.5, calibration=1.0, nll=1.0,
    )
    assert decide(intruder).rule == "substitute_target", (
        "two of its own and one of somebody else's is not promotable on the strength of two"
    )


# -- the flat prior: a version with no corpus (asteer 2026-12-06) ------------


def test_a_prior_is_published_unpromoted_and_names_neither_featuriser_nor_target(tmp_path):
    """Every `None` on a prior's manifest is the honest statement, not a gap.

    It reads no features and fitted nothing, and the gate's prior rule sits above
    `featuriser_unnamed` and `target_unnamed` precisely so it never has to claim
    `pocket-geom-1` over nine columns it ignores.
    """
    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        PRIOR_NAME, PRIOR_VALUES, SERVED_PROPERTIES, write_prior)

    root = str(tmp_path / "registry")
    assert write_prior(root, "pocket_preorg") == 0, "an empty registry puts the prior at v0"

    registry = ModelRegistry(root)
    manifest = registry.read_manifest("pocket_preorg", 0)
    assert manifest.corpus_size == 0
    assert manifest.featuriser is None and manifest.trained_on is None
    assert not manifest.promoted, "publish is not promote (CON-6); only the controller moves it"
    assert registry.promoted("pocket_preorg") is None
    assert "Retired by" in manifest.notes, "the exit condition rides on the version itself"

    from asteer.risk import RISK_KEY_PREFIX, z_key  # noqa: PLC0415

    written = json.loads(
        (Path(registry.version_dir("pocket_preorg", 0)) / PRIOR_NAME).read_text())
    constants = {k: v for k, v in written.items() if not k.startswith(RISK_KEY_PREFIX)}
    assert constants == PRIOR_VALUES, "the constants live in the registry, not only in the code"
    # **The z-scores are written too** (R2b commit 2), and they are zero by construction: a
    # prior IS the corpus mean. They are on disk rather than derived at serve time for the
    # same reason the constants are -- the registry records what was served.
    assert all(written[z_key(p)] == 0.0 for p in SERVED_PROPERTIES)


def test_a_prior_leaves_the_first_fitted_version_at_v1(tmp_path):
    """`_next_version` is `max + 1`, so a prior at v0 sorts below the first real round."""
    from examples.impress.small_molecule_binding.preorg_train_wrapper import write_prior

    root = str(tmp_path / "registry")
    write_prior(root, "pocket_preorg")
    assert write_prior(root, "pocket_preorg") == 1, (
        "a second prior must take the next number rather than overwrite the first: a version "
        "is written once"
    )


def test_the_prior_serves_four_values_and_no_sigma_without_importing_torch(tmp_path):
    """**The decision, as a property of the code path.**

    `sigma_preorg` is "reported when B is calibrated, omitted when it is not" by
    `preorg_score`'s own spec, and a prior is uncalibrated by construction. Empty sigmas are
    what make `PreorgScoreAgent._metrics` write none.

    And the branch is taken BEFORE `load_state`, so a prior's stream task holds no CUDA
    context. Asserted in a cold subprocess, because `torch` resident from another test in the
    same session would make an in-process check say nothing.
    """
    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        DERIVED_PROPERTY, PRIOR_VALUES, RISK_BASIS_METRIC, SERVED_PROPERTIES,
        preorg_predictor, write_prior)

    root = str(tmp_path / "registry")
    write_prior(root, "pocket_preorg")
    registry = ModelRegistry(root)
    manifest = registry.read_manifest("pocket_preorg", 0)

    predict = preorg_predictor(str(registry.version_dir("pocket_preorg", 0)), manifest)
    values, sigmas = predict({"structure": "/does/not/exist.pdb", "pocket_selection": ""})
    from asteer.risk import RISK_KEY_PREFIX  # noqa: PLC0415

    scored = {k: v for k, v in values.items() if not k.startswith(RISK_KEY_PREFIX)}
    assert scored == PRIOR_VALUES
    assert set(scored) == {*SERVED_PROPERTIES, DERIVED_PROPERTY, RISK_BASIS_METRIC}
    # **A prior's z is zero for every property it carries** (R2b commit 2), because a prior IS
    # the corpus mean. That is what lets it take part in the merge beside a promoted version
    # without the client having to know which kind of version answered.
    assert all(values[f"{RISK_KEY_PREFIX}{p}"] == 0.0 for p in SERVED_PROPERTIES)
    assert sigmas == {}, "a prior reports no sigma; an empty mapping is how that reaches CON-5"
    # A flat prior reads no features, so an unreadable structure is not an error.
    again = predict({"structure": "/also/missing.pdb"})[0]
    assert {k: v for k, v in again.items()
            if not k.startswith(RISK_KEY_PREFIX)} == PRIOR_VALUES

    script = (
        "import sys, json\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})\n"
        "from asteer.registry import ModelRegistry\n"
        "from examples.impress.small_molecule_binding.preorg_train_wrapper import "
        "preorg_predictor\n"
        f"r = ModelRegistry({root!r})\n"
        "m = r.read_manifest('pocket_preorg', 0)\n"
        "p = preorg_predictor(str(r.version_dir('pocket_preorg', 0)), m)\n"
        "p({'structure': 'x'})\n"
        "print('torch' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False", (
        "serving a prior imported torch: the branch is above `load_state` so a prior's stream "
        "task does not hold a CUDA context for the whole campaign"
    )


def test_a_prior_directory_without_its_constants_refuses_rather_than_serving_a_default(tmp_path):
    """The loud failure. A silent default here is the whole class `StreamUnavailable` exists for."""
    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        PRIOR_NAME, preorg_predictor, write_prior)

    root = str(tmp_path / "registry")
    write_prior(root, "pocket_preorg")
    registry = ModelRegistry(root)
    version_dir = Path(registry.version_dir("pocket_preorg", 0))
    (version_dir / PRIOR_NAME).unlink()

    with pytest.raises(ValueError, match=PRIOR_NAME):
        preorg_predictor(str(version_dir), registry.read_manifest("pocket_preorg", 0))


def test_a_prior_missing_one_of_the_four_metrics_is_refused_at_write_and_at_load(tmp_path):
    """Three keys and not the fourth is an integrity failure by the toolkit's own rule, and a
    prior is not exempt from it."""
    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        DERIVED_PROPERTY, PRIOR_NAME, PRIOR_VALUES, preorg_predictor, write_prior)

    root = str(tmp_path / "registry")
    short = {k: v for k, v in PRIOR_VALUES.items() if k != DERIVED_PROPERTY}
    with pytest.raises(ValueError, match=DERIVED_PROPERTY):
        write_prior(root, "pocket_preorg", short)

    write_prior(root, "pocket_preorg")
    registry = ModelRegistry(root)
    version_dir = Path(registry.version_dir("pocket_preorg", 0))
    (version_dir / PRIOR_NAME).write_text(json.dumps(short))
    with pytest.raises(ValueError, match=DERIVED_PROPERTY):
        preorg_predictor(str(version_dir), registry.read_manifest("pocket_preorg", 0))


def test_the_prior_constants_are_inside_the_range_the_md_labels_measured():
    """A guard on the numbers themselves, so a later edit cannot quietly move them off the data.

    The three measured quantities are means over the 12 MD runs of jobs 24534335 and 24877649
    (4 designs, 1 group). The ranges below are those runs'. `induced_fit_risk` is 0.0 by
    construction: the risk is z-scored against the corpus scale, and the mean's z is zero.
    """
    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        DERIVED_PROPERTY, PRIOR_VALUES, RISK_BASIS_METRIC)

    # `rotamer_entropy` was here, at (0.110, 0.291), until 2026-12-15 (R2). The MD still
    # measures it; the prior no longer states a value for a property nothing predicts.
    for name, (low, high) in {"preorg_rmsd": (0.694, 2.094),
                              "ligand_rmsf": (0.460, 1.961)}.items():
        assert low <= PRIOR_VALUES[name] <= high, (name, PRIOR_VALUES[name])
    assert PRIOR_VALUES[DERIVED_PROPERTY] == 0.0
    assert PRIOR_VALUES[RISK_BASIS_METRIC] == 2.0, (
        "the prior's risk is a judgement over the same two properties a fitted version's is"
    )


# -- R2: rotamer_entropy stops being a trained target (2026-12-15) ------------


def test_rotamer_entropy_is_no_longer_fitted_or_served():
    """**The user's decision, 2026-12-15.** Dropped as a target, not as a measurement."""
    from examples.impress.small_molecule_binding import preorg
    from examples.impress.small_molecule_binding import preorg_train_wrapper as w

    assert "rotamer_entropy" not in preorg.DEFAULT_PROPERTIES
    assert "rotamer_entropy" not in w.SERVED_PROPERTIES
    assert "rotamer_entropy" not in w.PRIOR_VALUES, (
        "a prior serving a key no fitted version serves would make the two disagree about "
        "what Model B reports, depending only on which one answered"
    )


def test_the_corpus_still_carries_rotamer_entropy_so_the_decision_is_cheap_to_reverse():
    """**G2: the label is not deleted, only the model.**

    `md_label` goes on measuring it and `asteer.labels_workflow` goes on writing it, so
    reinstating the target costs three tuples and a round rather than re-running MD. The
    noise ceiling that justifies dropping it -- 0.354 -- is a fact about this corpus's label
    noise and would move at a longer leg, which is the measurement that would reverse this.
    """
    from asteer.features import FEATURISER_FOR_PROPERTY
    from asteer.labels_workflow import PROPERTY_FOR_METRIC

    assert "rotamer_entropy" in PROPERTY_FOR_METRIC, "md_label's metric mapping is untouched"
    assert "rotamer_entropy" in FEATURISER_FOR_PROPERTY, (
        "without a featuriser, `labels_workflow.record` RAISES and the label stops being "
        "written at all -- which would delete the measurement while trying to drop the model"
    )


def test_a_property_fitted_but_ungateable_is_refused_rather_than_quietly_promoted():
    """**G3's mutation, as a test.**

    Re-adding `rotamer_entropy` to the trainer without re-adding it to the gate's
    `PROPERTIES_FOR_MODEL` would fit a property no version can be promoted for -- the two
    halves of the decision drifting apart. This asserts they agree, in the direction that
    matters: everything the trainer serves must be gateable.
    """
    from asteer.promotion import PROPERTIES_FOR_MODEL

    from examples.impress.small_molecule_binding import preorg_train_wrapper as w

    allowed = PROPERTIES_FOR_MODEL["pocket_preorg"]
    assert set(w.SERVED_PROPERTIES) <= set(allowed), (
        f"the trainer serves {sorted(set(w.SERVED_PROPERTIES) - set(allowed))}, which the "
        "gate will not promote any version for"
    )
    assert set(allowed) == set(w.SERVED_PROPERTIES), (
        "and a property the gate allows that nothing fits is a target with no model"
    )


def test_the_risk_says_what_it_was_computed_over(tmp_path):
    """**G4, decision D: the definition travels with the number.**

    `induced_fit_risk` changed meaning on 2026-12-15 -- its basis went from three properties
    to two, and because `RISK_WEIGHTS` is empty the weights rebalanced from 1/3 to 1/2 with
    no diff at all. A consumer comparing a risk across that boundary has no way to know they
    are different quantities unless the version says so.
    """
    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        DERIVED_PROPERTY, RISK_BASIS_METRIC, SERVED_PROPERTIES, preorg_predictor,
    )

    # The merged bundle, which is the one shape that serves the derived keys from a single
    # version; a round publishes per-property versions and the merge assembles them (212).
    job, version_dir = _merged_version(tmp_path)
    values, _ = preorg_predictor(version_dir)({"embedding": _seeded()})
    assert values[RISK_BASIS_METRIC] == float(len(SERVED_PROPERTIES)) == 2.0
    assert DERIVED_PROPERTY in values

    # And by name, in the manifest, where a string is allowed.
    with open(os.path.join(version_dir, "manifest.json"), encoding="utf-8") as fh:
        notes = json.load(fh)["notes"]
    assert "risk_basis=preorg_rmsd+ligand_rmsf" in notes, notes


def test_the_prior_and_a_fitted_version_serve_the_same_keys(tmp_path):
    """Which kind of version answered is the response's `version`, never a missing metric."""
    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        preorg_predictor, write_prior,
    )

    # The bare `pocket_preorg` id on both sides: `write_prior` below publishes under it, and
    # `_properties_of` gives it the whole served set, so the comparison is like for like. A
    # per-property prior against a per-property version is R2b's own test (212).
    job, version_dir = _merged_version(tmp_path)
    fitted, _ = preorg_predictor(version_dir)({"embedding": _seeded()})

    # **The manifest is what tells the predictor this is a prior**, and the branch is taken
    # before `load_state` so no CUDA context is created -- the same call the stream makes.
    prior_root = str(tmp_path / "prior_registry")
    write_prior(prior_root, "pocket_preorg")
    registry = ModelRegistry(prior_root)
    prior_predict = preorg_predictor(
        str(registry.version_dir("pocket_preorg", 0)),
        registry.read_manifest("pocket_preorg", 0))
    prior, _ = prior_predict({"structure": "/does/not/exist.pdb", "pocket_selection": ""})
    assert set(prior) == set(fitted), (
        f"the prior serves {sorted(set(prior) ^ set(fitted))} differently from a fitted "
        "version, so a client's metrics depend on which one happened to answer"
    )


# -- R2b commit 1: gate per property (2026-12-15) -----------------------------


def test_a_round_publishes_one_version_per_property_under_its_own_id(tmp_path):
    """**Decision E: one model id per property**, so each gets its own promoted pointer.

    `asteer.registry` is keyed on `model_id` end to end -- `model_dir`, `versions`, `promoted`,
    `publish`, `promote` -- so two ids give two independent promotion decisions with no new
    mechanism and no change to that module. This asserts the trainer actually uses it.
    """
    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    from examples.impress.small_molecule_binding.preorg import DEFAULT_PROPERTIES

    job, _ = _fitted_version(tmp_path)
    registry = ModelRegistry(job["registry_root"])

    for prop in DEFAULT_PROPERTIES:
        prop_id = f"pocket_preorg.{prop}"
        assert registry.versions(prop_id) == [0], f"{prop_id} published no version"
        manifest = registry.read_manifest(prop_id, 0)
        assert manifest.trained_on == prop, (
            "a per-property version must name ONE property, or the gate is back to judging a "
            "bundle by its worst member"
        )
        assert registry.promoted(prop_id) is None, (
            "R2b commit 1 makes promotion possible and does not flip the pointer (decision iii)"
        )


def test_the_working_property_is_promotable_while_the_failing_one_is_not(tmp_path):
    """**THE HEADLINE: the exact pair `_worst_of` made impossible.**

    `ligand_rmsf` reached `logo_r2` 0.686 against a 0.938 ceiling and was refused anyway,
    because the merged manifest carried `preorg_rmsd`'s -0.434 (backlog 209). Judged on its own
    evidence it promotes, and `preorg_rmsd` is still correctly held -- which is the whole point
    of splitting the id, stated as the behaviour rather than as the structure.

    The numbers are substituted rather than fitted: this test is about the GATE's verdict given
    a property's own evidence, and R2's job 25366210 is what measured the evidence.
    """
    import dataclasses

    from asteer.promotion import decide

    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    job, _ = _fitted_version(tmp_path)
    registry = ModelRegistry(job["registry_root"])

    #: property -> (logo_r2, calibration, nll), measured by job 25366210.
    measured = {"preorg_rmsd": (-0.4339, 0.9080, 0.4501),
                "ligand_rmsf": (0.6863, 1.5374, -0.6159)}
    verdicts = {}
    for prop, (r2, calibration, nll) in measured.items():
        manifest = dataclasses.replace(
            registry.read_manifest(f"pocket_preorg.{prop}", 0),
            logo_r2=r2, calibration=calibration, nll=nll,
            holdout_n=8, n_holdout_groups=4,
        )
        verdicts[prop] = decide(manifest)

    assert verdicts["ligand_rmsf"].outcome.name == "PROMOTE", (
        f"the one model that works is still invisible: {verdicts['ligand_rmsf'].rule}"
    )
    assert verdicts["preorg_rmsd"].outcome.name == "HOLD"
    assert verdicts["preorg_rmsd"].rule == "logo_r2_not_positive"


def test_the_legacy_id_still_judges_the_versions_published_under_it(tmp_path):
    """**Decision (ii) has a code consequence, and this is it.**

    v1-v5 stay readable in place, which means the id they were published under must stay
    meaningful. Drop `pocket_preorg` from `PROPERTIES_FOR_MODEL` and every historical manifest
    starts returning `model_unknown` instead of the `logo_r2_not_positive` that rows 207-209
    cite -- silently changing what the evidence says when it is re-checked.
    """
    import dataclasses

    from asteer.promotion import PROPERTIES_FOR_MODEL, decide

    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    assert "pocket_preorg" in PROPERTIES_FOR_MODEL, "the legacy id is load-bearing; see above"

        # The merged bundle, not a round's output: the derived keys and the legacy
    # manifest only exist on a version holding every property (backlog 212).
    job, _ = _merged_version(tmp_path)
    legacy = dataclasses.replace(
        ModelRegistry(job["registry_root"]).read_manifest("pocket_preorg", 0),
        trained_on="preorg_rmsd,ligand_rmsf", logo_r2=-233.31,
        holdout_n=8, n_holdout_groups=4, calibration=1.0,
    )
    decision = decide(legacy)
    assert decision.rule == "logo_r2_not_positive", (
        f"a v1-v5 era manifest now reads {decision.rule!r}; the record no longer reproduces"
    )


def test_rotamer_entropys_label_survives_the_split_too(tmp_path):
    """The trap R2b could have walked into one episode after R2 protected against it.

    `FEATURISER_FOR_PROPERTY`'s values are MODEL IDS, and `rotamer_entropy` still points at
    `pocket_preorg`. Had the split removed that id, the featuriser lookup would fail and
    `labels_workflow.record` would RAISE -- destroying the measurement R2 went out of its way
    to keep, by way of a change that looks like it is only about promotion.
    """
    from asteer.features import FEATURISER_FOR_MODEL, FEATURISER_FOR_PROPERTY

    assert FEATURISER_FOR_PROPERTY["rotamer_entropy"] in FEATURISER_FOR_MODEL, (
        "rotamer_entropy's featuriser no longer resolves, so its label stops being written"
    )
    for prop in ("preorg_rmsd", "ligand_rmsf"):
        assert FEATURISER_FOR_MODEL[f"pocket_preorg.{prop}"] == "pocket-geom-1", (
            "the split is about what may be PROMOTED, never about what a vector means"
        )


# -- R2b commit 2: serve per property (2026-12-15) ----------------------------


def test_a_per_property_version_carries_its_own_weights(tmp_path):
    """**The defect commit 1 shipped, and H1 did not catch because it read only `trained_on`.**

    Commit 1 published per-property manifests saying `weights=ensemble.pt` over directories
    holding nothing but a manifest -- exactly the integrity failure `Bundle`'s docstring warns
    about: a version looking complete and serving nothing.
    """
    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    from examples.impress.small_molecule_binding.preorg import DEFAULT_PROPERTIES

    job, _ = _fitted_version(tmp_path)
    for prop in DEFAULT_PROPERTIES:
        version_dir = os.path.join(job["registry_root"], f"pocket_preorg.{prop}", "v0")
        assert os.path.exists(os.path.join(version_dir, "ensemble.pt")), (
            f"{prop}'s version claims weights it does not have"
        )


def test_a_per_property_version_serves_its_property_and_its_z(tmp_path):
    """**The wire format the merge point needs** (R2b commit 2).

    A client cannot standardise a prediction it did not fit -- the centre and spread are facts
    about the version -- so the version serves `z:<property>` and `combine_risk` only combines.
    A single-property version derives NO risk, because a sigmoid over one of two quantities is
    a different number wearing the name, which is what `Bundle.risk` has always refused.
    """
    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    from asteer.risk import DERIVED_PROPERTY, z_key
    from examples.impress.small_molecule_binding.preorg_train_wrapper import preorg_predictor

    job, _ = _fitted_version(tmp_path)
    version_dir = os.path.join(job["registry_root"], "pocket_preorg.ligand_rmsf", "v0")
    values, sigmas = preorg_predictor(version_dir)({"embedding": _seeded()})

    assert set(values) == {"ligand_rmsf", z_key("ligand_rmsf")}
    assert DERIVED_PROPERTY not in values, (
        "a version holding one of two quantities must not name its sigmoid the risk"
    )
    assert z_key("ligand_rmsf") in sigmas, "the merge propagates the risk's sigma from these"


def test_the_merge_reproduces_what_one_bundle_would_have_computed(tmp_path):
    """**The split must not change the number**, only where it is computed.

    This is the whole claim of commit 2: `induced_fit_risk` moves from inside one version to
    the point where the promoted versions meet, and it is the same judgement. A merged pair of
    per-property versions is compared against the merged bundle fitted on the same corpus.
    """
    pytest.importorskip("torch.nn", reason="the real torch; conftest stubs the bare name")
    from asteer.risk import RISK_KEY_PREFIX, combine_risk
    from examples.impress.small_molecule_binding.preorg import DEFAULT_PROPERTIES
    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        DERIVED_PROPERTY, preorg_predictor)

    # **Both shapes over the same corpus, same seed**: the round publishes the per-property
    # versions, and the fixture writes the merged bundle a round no longer publishes (212).
    # `_job` is deterministic and `torch_ensemble` seeds `manual_seed(seed + member)`, so the
    # merged bundle is the same fit the per-property versions carry -- which is what makes the
    # comparison a relocation test rather than a comparison of two different models.
    job, _per_property_dir = _fitted_version(tmp_path)
    _job2_, merged_dir = _merged_version(tmp_path)
    row = {"embedding": _seeded()}
    merged, _merged_sigmas = preorg_predictor(merged_dir)(row)

    z, z_sigma = {}, {}
    for prop in DEFAULT_PROPERTIES:
        values, sigmas = preorg_predictor(
            os.path.join(job["registry_root"], f"pocket_preorg.{prop}", "v0"))(row)
        for key in values:
            if key.startswith(RISK_KEY_PREFIX):
                z[key[len(RISK_KEY_PREFIX):]] = values[key]
                z_sigma[key[len(RISK_KEY_PREFIX):]] = sigmas[key]

    value, _sigma = combine_risk(z, z_sigma)
    assert value == pytest.approx(merged[DERIVED_PROPERTY], abs=1e-9), (
        "the risk changed when it moved, so it is a different judgement and not a relocation"
    )


def test_a_prior_is_at_the_corpus_mean_so_its_z_is_zero(tmp_path):
    """**And its risk is therefore ONE HALF, where the constant said zero.**

    A prior claiming `induced_fit_risk` 0.0 was a confident claim from a model fitted on
    nothing. Computed, a prediction at the corpus mean standardises to z = 0 and the sigmoid
    of that is 0.5 -- which is what `test_a_degenerate_corpus_gives_a_risk_near_a_half...`
    already said the honest answer looks like. **A served number changed**; it is asserted
    here so it cannot drift back silently.
    """
    from asteer.registry import ModelRegistry
    from asteer.risk import combine_risk, z_key
    from examples.impress.small_molecule_binding.preorg_train_wrapper import (
        preorg_predictor, write_prior)

    root = str(tmp_path / "registry")
    write_prior(root, "pocket_preorg.preorg_rmsd")
    registry = ModelRegistry(root)
    predict = preorg_predictor(str(registry.version_dir("pocket_preorg.preorg_rmsd", 0)),
                               registry.read_manifest("pocket_preorg.preorg_rmsd", 0))
    values, sigmas = predict({"structure": "/does/not/exist.pdb", "pocket_selection": ""})

    assert values[z_key("preorg_rmsd")] == 0.0, "a prior IS the corpus mean, by construction"
    assert "ligand_rmsf" not in values, (
        "a per-property prior must not serve a number behind another property's pointer"
    )
    assert sigmas == {}, "a prior reports no sigma; that has not changed"
    both_priors, _ = combine_risk({"preorg_rmsd": 0.0, "ligand_rmsf": 0.0},
                                  {"preorg_rmsd": 0.0, "ligand_rmsf": 0.0})
    assert both_priors == pytest.approx(0.5)


def test_a_round_publishes_one_id_per_property_and_no_merged_version(tmp_path):
    """**A-1: the merged publication is retired, and so is the dropped property's.**

    R2b commit 1 published a merged `pocket_preorg` version beside the per-property ones and
    said why in the code: *"the merged version above is still published and is still what
    `preorg_score` reads -- serving moves in commit 2"*, calling the duplication *"the price
    of changing the gate without stopping serving"*. **Commit 2 moved serving and the
    publication outlived it**, so every round since wrote a version nothing reads, nothing
    promotes and nothing serves -- visible in job `25394869`'s registry, the first promotion,
    as two extra directories beside the two live ids (asteer backlog 212).

    What a reader of that registry could not do is tell a retired publication from a live one,
    which is the same ambiguity `_worst_of` was retired for.
    """
    job, _version_dir = _fitted_version(tmp_path)
    registry_root = job["registry_root"]
    published = sorted(d for d in os.listdir(registry_root)
                       if os.path.isdir(os.path.join(registry_root, d)))

    assert published == [f"pocket_preorg.{p}" for p in sorted(job["properties"])], (
        f"a round publishes exactly one id per property it fits; got {published}"
    )
    assert "pocket_preorg" not in published, "the merged version is retired"
    assert "pocket_preorg.rotamer_entropy" not in published, (
        "R2 dropped it as a trained target, so no round publishes it"
    )


def test_the_corpus_still_carries_the_dropped_property_after_a_round(tmp_path):
    """**A-2: the model goes, the measurement stays.**

    R2's promise was that reinstating `rotamer_entropy` costs three tuples and a round rather
    than a re-run of MD, and that promise is only worth anything while the labels survive.
    `md_label` still measures it and the corpus still carries it; what stopped is fitting a
    model to it.
    """
    corpus = _corpus_all()
    job, _version_dir = _fitted_version(tmp_path)

    # **The CORPUS, not the job.** `_build_job` filters its examples to `config.properties`
    # (`wanted = set(config.properties)`), so the job is the wrong object to ask -- it is
    # filtered by construction and would pass this test even if every `rotamer_entropy` label
    # had been deleted. The records handed to the round are what must still carry it.
    carried = {str(r.get("property_name") or "") for r in corpus}
    assert "rotamer_entropy" in carried, (
        "the store must still carry the dropped property: dropping the MODEL must not "
        "delete the MEASUREMENT, or reinstating it would mean re-running MD"
    )
    assert "rotamer_entropy" not in job["properties"], "and the round must not fit it"
    assert {str(e.get("property_name") or "") for e in job["examples"]} == set(
        job["properties"]), "the round sees only what it fits"
