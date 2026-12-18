"""Model B's round: the half that owns torch, and the half that owns the honesty.

Two things happen here and they are deliberately separable. **Fitting** is a five-member deep
ensemble of small MLPs with a heteroscedastic Gaussian head -- torch, and the only torch in
this example. **Evaluating** is a scaffold-cluster split, a held-out NLL, a calibration number
and a leave-one-group-out `r2` -- numpy and the standard library, and testable on a machine
with no torch at all.

The split matters because the evaluation is where a surrogate lies. A model that memorised a
near-duplicate of a held-out design scores well and reports a generalisation it does not have,
and nothing in the numbers shows it. So `fit` is an argument with a default rather than a
hard-wired call: a test drives a whole round -- split, metrics, manifest, completion marker --
with a deterministic stand-in, and what is exercised is every line that decides what gets
reported.

**`train_complete` is written last**, after the manifest is on disk, because the training
manager polls for that marker rather than for the checkpoint: on Dragon a task can run to
completion and never resolve its future.

**Insufficient evidence is a result, not a failure.** `LabelRecord` carries no scaffold
cluster -- the cluster is a property of the design, which lives in impress-a's tree -- so a
corpus can arrive with nothing to group by. When it does, this writes a manifest with
`nll`, `calibration` and `logo_r2` all `None`, which the promotion gate reads as
`INSUFFICIENT_EVIDENCE` rather than as a pass. The alternative, a random split, is the single
most common way a surrogate's reported accuracy is wrong.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

#: Mirrors `rome.trainer.TRAIN_COMPLETE_MARKER`; a literal so this file imports nothing from
#: ROME and can be run as a bare script on an allocation.
TRAIN_COMPLETE_MARKER = "train_complete"

__all__ = ["run_round", "main", "scaffold_split", "evaluate", "Ensemble", "Bundle",
           "load_state", "preorg_predictor", "STATE_NAME", "TRAIN_COMPLETE_MARKER",
           "DERIVED_PROPERTY", "SCALE_FLOOR", "SERVED_PROPERTIES", "RISK_BASIS_METRIC",
           "PRIOR_NAME", "PRIOR_VALUES", "write_prior"]


#: Where a published version keeps its weights. `ModelRegistry.version_dir` reserves the
#: directory and deliberately prescribes no format -- *"a trainer writes its weights in here
#: in whatever shape it likes"* -- so the name is the trainer's to declare and the stream's
#: loader to read.
#: The one metric Model B reports that is derived rather than measured (decision L2).
#:
#: **Spelled here and in `preorg.py`, with a test asserting the two agree** -- the same shape
#: item 66 settled for `PROPERTY_FOR_METRIC`. The driver must import nothing heavy (CON-4) and
#: this module owns torch, so the wrapper cannot import the driver and the driver cannot import
#: the wrapper. A test is what keeps one string one string.
# **Imported, not retyped** (R2b commit 2). IMPRESS's client now merges this metric across two
# versions and cannot import this module, so the name lives in `asteer.risk` where all three
# repos can read it. Re-exported here because `preorg.py` and the tests import it from here.
from asteer.risk import DERIVED_PROPERTY  # noqa: E402, PLC0415

#: The quantities a served version must hold, because `preorg_score/spec.yaml` puts each of
#: them in `metrics_reported` and a missing one is an integrity failure by the toolkit's own
#: rule.
#:
#: A round may name fewer -- a corpus with only one label type is a real situation and fitting
#: it is honest -- but the result is **not servable**, and `preorg_predictor` says so by name
#: rather than serving some keys and omitting others. `sigmoid(z)` over one quantity is a
#: perfectly good number and a different one from the judgement over two, and giving it the
#: same name is how a metric quietly changes meaning between versions.
#:
#: **THIS TUPLE SHRANK FROM THREE TO TWO ON 2026-12-15** (R2), so `induced_fit_risk` IS a
#: different number from this version on, and that is the thing the paragraph above warns
#: about happening silently. It does not happen silently here:
#:
#: - `RISK_BASIS_METRIC` is served beside the risk, so a consumer can tell the two apart;
#: - `run_round` writes the property names into the manifest's notes;
#: - **`Bundle.RISK_WEIGHTS` is `{}`**, so the weights fall back to `1/len(ensembles)` and
#:   rebalanced from 1/3 to 1/2 **with no diff at all** -- which is the second reason this
#:   needed recording rather than a comment.
#:
#: **Risk values from before and after this version are not comparable.**
SERVED_PROPERTIES: tuple = ("preorg_rmsd", "ligand_rmsf")

#: How many properties `induced_fit_risk` was computed over, served beside it.
#:
#: **A count and not a name list, because the channel carries floats.** A tool's metrics are
#: `dict[str, float]` (`PreorgScoreAgent._metrics`), so a string cannot be served at all --
#: and a count is enough for the failure the guard in `Bundle.risk` names, which is a
#: consumer unable to tell a 2-property risk from a 3-property one. The names go in the
#: manifest, where a string is allowed and where a response's version can be looked up.
from asteer.risk import RISK_BASIS_METRIC  # noqa: E402, PLC0415

#: Where a prior keeps its constants, beside the weights a fitted version would write. A file
#: rather than a constant in this module, so the registry records what was actually served: a
#: reader of `v0/prior.json` sees the numbers without reading this code at the right commit.
PRIOR_NAME = "prior.json"

#: **The flat prior Model B serves before it has data** (asteer backlog, 2026-12-06,
#: `plans/2026-12-06-model-b-prior-episode.md` in the integration repo).
#:
#: The three measured quantities are the MEANS of every MD label this project holds: **12 runs
#: over 4 distinct designs**, jobs `24534335` and `24877649`, all four designs from one job so
#: **one group**, against promotion bars of 8 held-out points in 4 groups. That is why a prior
#: exists at all -- the corpus cannot grow until the loop runs and the loop cannot run until
#: `preorg_score` gets an answer.
#:
#: **At the PRE-162 label definition**, and this is recorded rather than silently refreshed:
#: IMPRESS `5990dd3` moved the labels onto the second half of each run, which raises
#: `preorg_rmsd` by up to 21%. The numbers are not recomputed because a FLAT prior ties every
#: node on every objective, so its values change no ranking -- only the record of where they
#: came from, which is here.
#:
#: **Flat, and that is a decision rather than laziness.** `preorg_score` feeds the FK potential,
#: so a prior that varied with pocket geometry would choose which designs get labelled -- and
#: that corpus is what the real Model B is then fitted on. A constant potential gives uniform
#: particle weights, so resampling is a no-op and the sampler is plain diffusion: no
#: information, therefore no gradient.
#:
#: `induced_fit_risk` is **0.0** by construction. The risk is a judgement z-scored against the
#: corpus scale (decision L2), and the corpus mean's z-score is zero.
PRIOR_VALUES: Dict[str, float] = {
    "preorg_rmsd": 1.401,
    "ligand_rmsf": 0.908,
    DERIVED_PROPERTY: 0.0,
    # **The basis the risk above was computed over** (R2, decision D). It lives HERE rather
    # than being added by the prior's predictor, so a prior and a fitted version serve
    # byte-identical key sets and no client's metrics depend on which one answered.
    RISK_BASIS_METRIC: float(len(SERVED_PROPERTIES)),
}

#: The smallest standard deviation a property's corpus may have before the z-score stops
#: meaning anything. A corpus whose labels are all equal has no scale, and dividing by zero
#: would make every z infinite rather than undefined -- so the floor is what keeps the risk a
#: number, and it is large enough that a degenerate corpus produces a risk near 0.5 rather
#: than a confident 0 or 1.
SCALE_FLOOR = 1e-6

STATE_NAME = "ensemble.pt"

#: The bounds on `log_var`, as a pair rather than two literals repeated at every use. They are
#: unchanged by the 2026-12-14 fix; **what changed is how a prediction is held inside them.**
LOG_VAR_BOUNDS = (-6.0, 4.0)

#: How a member's raw second output becomes `log_var`, and **it travels with the weights**
#: (`Ensemble.variance_transform`), because the two rules disagree about what a given raw value
#: means. A saturated raw `+13` reads as `+4.0` under either, so the difference hides -- but a
#: healthy raw `-2.35` is `log_var = -2.35` under `clamp` and `-5.13` under `sigmoid`, which is
#: `sd` 0.31 against `sd` 0.077. Reinterpreting a stored checkpoint that way is wrong in exactly
#: the way `Ensemble.__init__` already documents for `property_name`: *finite, plausible, and a
#: different model*.
#:
#: ``clamp``    `torch.clamp(raw, lo, hi)`. **Every version up to v5 was fitted under this**, and
#:              it is the default for a state file that names no transform, so those versions go
#:              on serving precisely what they always served -- they are the evidence rows 207,
#:              208 and 209 rest on.
#: ``sigmoid``  `lo + (hi - lo) * sigmoid(raw)`. The same bounds with a gradient everywhere.
VARIANCE_TRANSFORMS = ("clamp", "sigmoid")

#: What a new fit uses, and **it is still `clamp`, because the alternative was MEASURED AND IS
#: WORSE.** `sigmoid` was the obvious fix for the saturation job `25299408` found, and refitting
#: v5's corpus under it took `preorg_rmsd` from 1 member of 5 pinned at the ceiling to **4 of 5**,
#: with raw outputs running to `+27`. The reason is the opposite of the intuition: `clamp`'s zero
#: gradient *freezes* a runaway member where it crosses, while `sigmoid`'s small-but-nonzero
#: gradient lets it keep climbing into a region it can never climb back from. **The clamp was
#: limiting the damage.** Kept as a named option because the probe reproduces that refutation
#: (`--variance-transform sigmoid`), which is a recorded finding rather than dead code.
DEFAULT_VARIANCE_TRANSFORM = "clamp"

#: The fraction of the epoch budget the mean head trains ALONE, under plain squared error,
#: before the NLL is switched on -- `None` means `epochs // 4`.
#:
#: **This is the fix, and it is the measured one.** The saturation is not a parameterisation
#: problem: early in training the mean is bad, so the residuals are genuinely large, so the NLL
#: correctly drives `log_var` toward the ceiling -- and by the time the mean is good the variance
#: head has left the range where it can be corrected. Warming the mean up first means the
#: variance head never sees a residual it has to go to `exp(4)` to explain. Measured on v5's
#: corpus, with `y` standardised and the clamp kept, held-out `calibration` went
#: `preorg_rmsd` 0.0158 -> **0.756**, `rotamer_entropy` 0.0204 -> **0.955**, `ligand_rmsf`
#: 0.0006 -> **1.439**, all three inside the gate's band of `[0.1, 5.0]`, where **1.0 is
#: correct**; held-out NLL fell on all three.
VARIANCE_WARMUP_FRACTION = 0.25

#: Whether a fit standardises its target before regressing it. **Measured, not assumed.**
#: Standardising `y` alone moved two of three properties into the calibration band on its own
#: (0.0158 -> 0.667, 0.0204 -> 1.356) and cut every held-out NLL; with the warm-up it moved all
#: three.
#:
#: **`x` is deliberately NOT standardised, and that is also measured.** Doing it as well was
#: catastrophic -- `calibration` 50 to 111, i.e. wildly OVERconfident, on every property and
#: under both transforms. `pocket-geom-1` carries near-constant columns, and dividing those by
#: their own spread turns a column that says nothing into the loudest feature in the vector.
STANDARDISE_TARGET = True


def log_var_from(raw: Any, transform: str) -> Any:
    """A member's raw second output, mapped into `LOG_VAR_BOUNDS` by the named rule.

    One function so the fit and the prediction cannot disagree about it. They used to share a
    literal `clamp(-6.0, 4.0)` written twice, which is survivable; a transform that is a stored
    property of the weights is not, because the two copies would drift apart silently.
    """
    lo, hi = LOG_VAR_BOUNDS
    if transform == "clamp":
        return raw.clamp(lo, hi)
    if transform == "sigmoid":
        return lo + (hi - lo) * raw.sigmoid()
    raise ValueError(
        f"unknown variance transform {transform!r}; this ensemble's weights name a rule this "
        f"code does not implement, and guessing one would serve a different model under the "
        f"same version. Known: {list(VARIANCE_TRANSFORMS)}"
    )

Predictor = Callable[[Sequence[Sequence[float]]], Tuple[List[float], List[float]]]
Fitter = Callable[[List[Dict[str, Any]], Dict[str, Any]], Predictor]


# -- the split ---------------------------------------------------------------


def scaffold_split(examples: Sequence[Dict[str, Any]], fraction: float,
                   ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Whole scaffold clusters to one side or the other, largest-first.

    **The boundary never splits a cluster.** A random split leaves near-duplicates of held-out
    designs in the training set, so the model scores well by having memorised a neighbour. That
    is invisible in the reported numbers, which is what makes it worth code rather than a note.

    Largest-first overshoots the fraction less than filling smallest-first, and is
    deterministic given the same clusters. Returns `([], [])` when any example is ungrouped:
    the caller reports insufficient evidence rather than falling back to a random split.

    **The arithmetic is `asteer.grouping.holdout_indices` and no longer lives here** (item 50,
    episode J20). It was implemented twice -- here over corpus rows and in AuCaM's
    `campaigns/asd_campaign/acquisition.py` over `Candidate` objects -- and one rule in two
    repos whose failure is *silent* is the duplication worth removing first. Both copies were
    run against the shared implementation over every cluster-size composition of up to 12
    designs at eight fractions and agreed everywhere, so the move changed no split
    (`asteer/tests/test_grouping.py`).

    What stays here is the shape of the refusal: this function *returns* `([], [])`, because
    its caller turns that into `INSUFFICIENT_EVIDENCE` in a manifest, where AuCaM's copy lets
    the same condition raise at a batch it is about to spend ATM hours on.

    The import is function-local because this module owns torch and its driver must import
    nothing heavy (CON-4); `asteer` is stdlib-only, and this keeps every asteer import in this
    file the same shape.
    """
    from asteer.grouping import Ungrouped, holdout_indices  # noqa: PLC0415

    try:
        train_at, holdout_at = holdout_indices([e.get("group") for e in examples], fraction)
    except Ungrouped:
        return [], []
    train = [examples[i] for i in train_at]
    holdout = [examples[i] for i in holdout_at]
    if not train or not holdout:
        return [], []
    return train, holdout


# -- the metrics -------------------------------------------------------------


def _gaussian_nll(y: Sequence[float], mean: Sequence[float], sigma: Sequence[float]) -> float:
    """Mean negative log likelihood of a heteroscedastic Gaussian, in nats."""
    total = 0.0
    for truth, mu, sd in zip(y, mean, sigma):
        var = max(float(sd) ** 2, 1e-12)
        total += 0.5 * (math.log(2.0 * math.pi * var) + (truth - mu) ** 2 / var)
    return total / max(len(y), 1)


def _calibration(y: Sequence[float], mean: Sequence[float], sigma: Sequence[float]) -> float:
    """Mean squared z-score. **1.0 is calibrated**, above 1 overconfident, below 1 timid.

    Chosen over a coverage fraction because at 4-8 held-out points a coverage number can only
    take a handful of values and reads as precise when it is not.
    """
    total = 0.0
    for truth, mu, sd in zip(y, mean, sigma):
        total += ((truth - mu) / max(float(sd), 1e-6)) ** 2
    return total / max(len(y), 1)


def _r2(y: Sequence[float], pred: Sequence[float]) -> Optional[float]:
    if len(y) < 2:
        return None
    bar = sum(y) / len(y)
    total = sum((t - bar) ** 2 for t in y)
    if total <= 0.0:
        return None
    residual = sum((t - p) ** 2 for t, p in zip(y, pred))
    return 1.0 - residual / total


def evaluate(examples: List[Dict[str, Any]], job: Dict[str, Any], fit: Fitter,
             ) -> Dict[str, Any]:
    """Held-out NLL and calibration, plus leave-one-group-out `r2`, or why neither exists.

    `logo_r2` is reported **even when negative**: below zero means predicting the campaign's
    mean beats the model, which is exactly the finding that catches a self-confirming
    objective, and omitting it would turn the one honest number into a missing one.

    The **group count rides beside the value** (CON-13). At 20-40 samples with a 20% holdout a
    round is judged on 4-8 points, and `logo_r2` is near-meaningless below about four groups,
    so a gate that saw only the number would read noise as evidence.
    """
    report: Dict[str, Any] = {
        "nll": None, "calibration": None, "logo_r2": None,
        "holdout_n": 0, "n_groups": len({e.get("group") for e in examples if e.get("group")}),
        # Groups the grouped fold ACTUALLY held out, which is not the corpus count: a group
        # whose removal leaves fewer than two training rows is skipped below, and J2 measured
        # a clustering of this data that is 2,487 singletons out of 2,508 groups. The gate
        # reads this one (asteer J5, rule 3).
        "n_holdout_groups": 0,
        "validated": False, "reason": "",
    }
    train, holdout = scaffold_split(examples, float(job["holdout_fraction"]))
    if not holdout:
        report["reason"] = (
            "no scaffold-cluster split was possible: at least one record carries no "
            f"metadata['scaffold'], or one cluster holds the whole corpus of {len(examples)}. "
            "A random split would report a generalisation this model has not shown."
        )
        return report
    if len(holdout) < int(job["min_holdout_n"]):
        report["reason"] = (
            f"{len(holdout)} held-out points, below the declared floor of "
            f"{job['min_holdout_n']} (CON-13). The split happened; the evidence is too thin "
            "to read, which is a different thing from the model being bad."
        )
        report["holdout_n"] = len(holdout)
        return report

    predict = fit(train, job)
    mean, sigma = predict([e["x"] for e in holdout])
    truth = [e["y"] for e in holdout]
    report["nll"] = _gaussian_nll(truth, mean, sigma)
    report["calibration"] = _calibration(truth, mean, sigma)
    report["holdout_n"] = len(holdout)

    groups = sorted({str(e["group"]) for e in examples})
    if len(groups) >= 3:
        pooled_truth: List[float] = []
        pooled_pred: List[float] = []
        held_out = 0
        for held in groups:
            inner_train = [e for e in examples if str(e["group"]) != held]
            inner_test = [e for e in examples if str(e["group"]) == held]
            if len(inner_train) < 2 or not inner_test:
                continue
            inner_mean, _ = fit(inner_train, job)([e["x"] for e in inner_test])
            pooled_pred.extend(inner_mean)
            pooled_truth.extend(e["y"] for e in inner_test)
            held_out += 1
        report["n_holdout_groups"] = held_out
        if len(pooled_truth) >= 3:
            report["logo_r2"] = _r2(pooled_truth, pooled_pred)
    report["validated"] = report["logo_r2"] is not None
    if not report["validated"]:
        report["reason"] = (
            f"{len(groups)} scaffold clusters: a leave-one-group-out estimate needs at least "
            "three, and is near-meaningless below about four. Held-out NLL and calibration "
            "are reported; logo_r2 is not invented."
        )
    return report


# -- the fit (the only torch in this example) --------------------------------


def _nets(n_features: int, job: Dict[str, Any]):
    """The architecture, built in one place so a load rebuilds exactly what a fit built.

    Two copies of a layer stack is how a checkpoint comes to load into the wrong shape and
    still produce finite numbers -- `torch.load` would raise on a size mismatch, but a
    changed activation or a changed output width would not.
    """
    from torch import nn  # noqa: PLC0415

    members = []
    for _ in range(int(job["n_members"])):
        layers: List[Any] = []
        width = n_features
        for hidden in job["hidden"]:
            layers += [nn.Linear(width, int(hidden)), nn.SiLU()]
            width = int(hidden)
        members.append(nn.Sequential(*layers, nn.Linear(width, 2)))
    return members


class Ensemble:
    """Five nets, callable as a `Predictor` and writable to a version directory.

    A class rather than the closure this used to return, because a closure is a `Predictor`
    and nothing else: the weights it holds cannot be written anywhere, so every round's model
    died with the process that fitted it (backlog item 52).
    """

    def __init__(self, members: List[Any], job: Dict[str, Any], n_features: int) -> None:
        self.members = members
        self.hidden = [int(h) for h in job["hidden"]]
        self.n_members = int(job["n_members"])
        self.n_features = int(n_features)
        # **What this ensemble actually regressed on, and what produced its inputs.**
        # Both travel with the weights rather than being read off a module constant at serve
        # time (J8). The property because `preorg_predictor` used to take it from
        # `preorg.DEFAULT_PROPERTY`, so an ensemble fitted on `rotamer_entropy` would have
        # served its numbers under the key `preorg_rmsd`; the featuriser because a predictor
        # that embeds with one and was fitted with another is wrong in a way that produces
        # finite, plausible numbers.
        self.property_name = str(job.get("property_name") or "")
        self.featuriser = str(job.get("featuriser") or "")
        # **And how its raw output becomes a variance**, for the same reason and with one
        # addition: unlike the other two, this one cannot be checked against anything. A
        # mislabelled property is caught by whoever reads the key; a mis-transformed variance
        # is a plausible number. **The default is the OLD rule**, so a state file written
        # before 2026-12-14 keeps its meaning rather than acquiring this version's.
        self.variance_transform = str(
            job.get("variance_transform") or DEFAULT_VARIANCE_TRANSFORM)
        if self.variance_transform not in VARIANCE_TRANSFORMS:
            raise ValueError(
                f"variance_transform {self.variance_transform!r} is not one of "
                f"{list(VARIANCE_TRANSFORMS)}"
            )
        # **The target scaler this ensemble regressed in, and it travels with the weights for
        # the reason the two fields above do**: the nets predict standardised `y`, so serving
        # their output without the scaler would report a `mu` in units of standard deviations
        # under a key whose consumers read nanometres. `(0.0, 1.0)` is the identity and is what
        # a state file written before this field existed reads -- those nets were fitted on raw
        # `y`, so the identity is not a fallback, it is their actual scaler.
        #
        # **Not the same thing as `Bundle.scale`**, which is computed over every row of the
        # corpus to z-score the three properties against each other for `induced_fit_risk`.
        # This one is computed over this ensemble's own TRAINING rows, because a scaler fitted
        # on the holdout would leak it into the fit.
        self.y_centre = float(job.get("y_centre") or 0.0)
        self.y_spread = max(float(job.get("y_spread") or 1.0), SCALE_FLOOR)

    def __call__(self, rows: Sequence[Sequence[float]]) -> Tuple[List[float], List[float]]:
        import torch  # noqa: PLC0415

        with torch.no_grad():
            grid = torch.tensor(list(rows), dtype=torch.float32)
            means, variances = [], []
            for net in self.members:
                out = net(grid)
                means.append(out[:, 0])
                variances.append(log_var_from(out[:, 1], self.variance_transform).exp())
            stacked = torch.stack(means)
            mu = stacked.mean(0)
            # Total variance = mean aleatoric + spread of the means (epistemic).
            #
            # **This line is the amplifier job 25299408 measured, and it is deliberately
            # unchanged.** One member pinned at the ceiling contributed `exp(4)/5 = 10.92`
            # where the other four contributed 0.08 between them -- but the mean of the
            # components' variances plus the spread of their means IS the variance of the
            # mixture, so the arithmetic is right and the saturated member was the defect.
            # Changing the cause and the amplifier in one commit would make neither
            # attributable.
            var = torch.stack(variances).mean(0) + stacked.var(0, unbiased=False)
            sd = var.clamp(min=1e-12).sqrt()
            # Back to the data's units. The mean is affine so it takes the centre too; the
            # standard deviation is a scale and takes only the spread. Getting that pair the
            # wrong way round is the classic error here and it produces plausible numbers.
            return ((mu * self.y_spread) + self.y_centre).tolist(), (sd * self.y_spread).tolist()

    def save(self, version_dir: str) -> str:
        import torch  # noqa: PLC0415

        path = os.path.join(version_dir, STATE_NAME)
        torch.save({"hidden": self.hidden, "n_members": self.n_members,
                    "n_features": self.n_features,
                    "property_name": self.property_name,
                    "featuriser": self.featuriser,
                    "variance_transform": self.variance_transform,
                    "y_centre": self.y_centre, "y_spread": self.y_spread,
                    "members": [m.state_dict() for m in self.members]}, path)
        return STATE_NAME


def load_state(version_dir: str, manifest: Any = None) -> Bundle:
    """The `build` a stream hands `surrogate_stream`: a version directory in, a `Bundle` out.

    Raises when the directory holds no weights, which `streams.load_promoted` turns into an
    `Unavailable` naming the directory. A loader that fell back to an untrained ensemble would
    serve a confident-looking sigma from no evidence at all.

    **A pre-J12 single-property state file is refused by name**, not silently adapted. Its
    numbers are fine; what it does not carry is the corpus scale, and without that
    `induced_fit_risk` cannot be derived -- so serving it would mean either omitting a metric
    `metrics_reported` requires or inventing the scale here, and the second is how a risk
    acquires a unit nobody wrote down.
    """
    import torch  # noqa: PLC0415

    path = os.path.join(version_dir, STATE_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no {STATE_NAME} in {version_dir}: this version was published with a manifest "
            "and no weights, so there is nothing to serve"
        )
    state = torch.load(path, map_location="cpu", weights_only=False)
    if "ensembles" not in state:
        raise ValueError(
            f"{version_dir} holds a single-property ensemble, written before J12. It carries "
            "no corpus scale, so `induced_fit_risk` cannot be derived from it -- and "
            f"`preorg_score` requires all four metrics. Refit the round; it now fits "
            "every property it names in one pass."
        )
    ensembles: Dict[str, Any] = {}
    for prop, saved in state["ensembles"].items():
        # **The default here is `"clamp"` and it is NOT `DEFAULT_VARIANCE_TRANSFORM`.** A new
        # fit should use this version's rule; a state file written before the field existed
        # was fitted under the old one, and giving it today's default would reinterpret every
        # weight in v1-v5 -- a healthy raw `-2.35` would go from `sd` 0.31 to `sd` 0.077 while
        # the manifest went on claiming the same metrics. The two defaults answer different
        # questions and must not be shared.
        job = {"n_members": saved["n_members"], "hidden": saved["hidden"],
               "property_name": prop, "featuriser": state.get("featuriser", ""),
               "variance_transform": saved.get("variance_transform") or "clamp",
               # Identity for a state file written before the scaler existed: those nets
               # really were fitted on raw `y`, so this is their scaler, not a default.
               "y_centre": saved.get("y_centre") or 0.0,
               "y_spread": saved.get("y_spread") or 1.0}
        members = _nets(int(saved["n_features"]), job)
        for net, weights in zip(members, saved["members"]):
            net.load_state_dict(weights)
            net.eval()
        ensembles[prop] = Ensemble(members, job, int(saved["n_features"]))
    return Bundle(ensembles, state.get("scale") or {}, state.get("featuriser", ""))


def _properties_of(model_id: str) -> tuple:
    """Which of Model B's properties this id serves.

    A per-property id is `<base>.<property>` (R2b, decision E); anything else serves the whole
    set, which is what keeps the legacy `pocket_preorg` id and the v1-v5 versions readable.
    """
    suffix = str(model_id).rsplit(".", 1)[-1]
    return (suffix,) if suffix in SERVED_PROPERTIES else tuple(SERVED_PROPERTIES)


def write_prior(registry_root: str, model_id: str,
                values: Optional[Dict[str, float]] = None) -> int:
    """Publish a version with **no corpus**: the flat prior, unpromoted, as `v0`.

    **Published, not promoted.** `ModelRegistry.publish` refuses a manifest that claims to be
    promoted, and only the controller moves the pointer (CON-6). A prior is admitted by
    `asteer.promotion.decide` like anything else -- under `PromotionBars(allow_prior_model=True)`,
    which a campaign sets in its own code -- and the decision it returns names the rule
    `prior_model_allowed`, so a prior promotion is greppable in provenance.

    **`featuriser` and `trained_on` are left `None`, and that is the honest statement.** This
    version reads no features and fitted nothing. The gate's prior rule is checked above
    `featuriser_unnamed` and `target_unnamed` precisely so a prior never has to claim
    `pocket-geom-1` over nine columns it ignores -- which would be the one lie the whole gate
    exists to catch.

    Returns the version number written. `v0` when the registry is empty, which is also where
    `_next_version` would have put the first real round -- so a prior pushes the first fitted
    version to `v1` and sorts below it rather than colliding with it.
    """
    import datetime  # noqa: PLC0415

    from asteer.contracts import ModelManifest  # noqa: PLC0415
    from asteer.registry import ModelRegistry  # noqa: PLC0415
    from asteer.risk import z_key  # noqa: PLC0415

    payload = dict(PRIOR_VALUES if values is None else values)
    # **R2b commit 2: a per-property id gets a per-property prior.** Each promoted pointer is
    # independent, so each id needs something to serve when nothing is promoted for it; a
    # prior carrying both properties under one id would put a number for `ligand_rmsf` behind
    # `preorg_rmsd`'s pointer.
    own = _properties_of(model_id)
    if set(own) != set(SERVED_PROPERTIES):
        payload = {p: payload[p] for p in own if p in payload}
    # **z = 0 BY CONSTRUCTION, and this is the prior's whole claim.** The prior is the corpus
    # mean, so its standardised prediction is exactly zero -- and that is what lets a prior
    # take part in the merge beside a promoted version (decision i) without the client
    # knowing which kind answered. It carries NO sigma, as it never has.
    for prop in own:
        payload.setdefault(z_key(prop), 0.0)
    if set(own) == set(SERVED_PROPERTIES):
        missing = [p for p in (*SERVED_PROPERTIES, DERIVED_PROPERTY) if p not in payload]
        if missing:
            raise ValueError(
                f"a prior must carry every key `preorg_score` puts in `metrics_reported`; "
                f"missing {missing}. Serving three and omitting the fourth is an integrity "
                "failure by the toolkit's own rule, and a prior is not exempt from it"
            )
    registry = ModelRegistry(registry_root)
    version = (max(existing) + 1) if (existing := registry.versions(model_id)) else 0
    manifest = ModelManifest(
        model_id=model_id,
        version=version,
        trained_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        corpus_size=0,
        git_sha="",
        featuriser=None,
        trained_on=None,
        notes=("flat prior: constants, fitted on nothing, so the design chain has something to "
               "consult before the first label exists. Retired by the first version clearing "
               "the gate's min_holdout_n and min_holdout_groups on a measured property "
               "(asteer plans/2026-12-06-model-b-prior-episode.md)"),
    )
    registry.publish(manifest)
    # Written AFTER publish, so a directory that exists always holds a readable manifest: the
    # reverse order leaves `promoted()` able to name a version whose manifest is not there yet.
    path = os.path.join(str(registry.version_dir(model_id, version)), PRIOR_NAME)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    return version


def _prior_predictor(version_dir: str):
    """`features -> (values, {})` from `prior.json`. No torch, no featuriser, no sigma.

    **No sigma is the decision and not an omission** (2026-12-06). `preorg_score`'s spec already
    describes this case -- `sigma_preorg` is *"reported when B is calibrated, omitted when it is
    not"* and is deliberately absent from `metrics_reported`. A prior is uncalibrated by
    construction, and `ServedModel.respond` turns an empty mapping into no sigmas at all, so the
    client writes no `sigma_preorg` and nothing downstream reads a confidence that does not
    exist.
    """
    path = os.path.join(version_dir, PRIOR_NAME)
    if not os.path.exists(path):
        raise ValueError(
            f"{version_dir} declares corpus_size 0 but holds no {PRIOR_NAME}, so there is "
            "nothing to serve. A prior keeps its constants in the version directory precisely "
            "so the registry records what was served; refusing here is the loud failure"
        )
    with open(path, encoding="utf-8") as fh:
        values = {str(k): float(v) for k, v in json.load(fh).items()}
    # **Per-property since R2b commit 2**: this id's own properties, plus the derived metric
    # only when the id serves every one of them. A per-property prior carries one property and
    # no risk, exactly as the fitted version for that id does -- the four-metric contract is a
    # statement about the MERGE now, and the merge is where it is checked.
    # The id is the version directory's parent: `<registry>/<model_id>/v<N>`, which is the
    # layout `asteer.registry` documents and owns.
    own = _properties_of(os.path.basename(os.path.dirname(os.path.normpath(version_dir))))
    wanted = (*own, DERIVED_PROPERTY) if set(own) == set(SERVED_PROPERTIES) else own
    missing = [p for p in wanted if p not in values]
    if missing:
        raise ValueError(
            f"{path} is missing {missing}, which {list(wanted)} requires. Serving some keys "
            "and omitting another is an integrity failure by the toolkit's own rule"
        )

    def predict(features):  # noqa: ARG001 -- a flat prior reads no features, by decision
        # The prior serves the same keys a fitted version does, this one included: a client
        # that branched on whether the basis was present would be branching on which kind of
        # version answered, which is what the version in the response already says.
        return dict(values), {}

    return predict


def preorg_predictor(version_dir: str, manifest: Any = None):
    """The `build` a stream is handed: a version directory in, `features -> values` out.

    **The featuriser is `asteer.features.embed`, and that is the whole point of this function.**
    Model B trains on `LabelRecord.metadata["embedding"]` and impress-a's `preorg_score` client
    sends `{"structure", "pocket_selection"}`; until 2026-11-22 the only thing that turned one
    into the other lived in a test harness, where only the serving side could reach it and the
    corpus side was written by hand to match. Going through `embed` here means a corpus row and
    a score request agree because they share a function rather than because two copies were
    kept in step.

    **Which featuriser is named, and it is Model B's own** (asteer J4). `embed` no longer has
    a default: a single module-level featuriser is what let a corpus row and a request disagree
    while both looked fine, and `FEATURISER_FOR_MODEL` is now the one place that correspondence
    is written. This asks for it by model id rather than by name, so the day Model B's
    featuriser changes, this call follows without being edited.

    **And both are checked against the weights rather than assumed** (J8). Two separate
    defects, both of which produce finite, plausible numbers:

    - the served key used to be `preorg.DEFAULT_PROPERTY`, a module constant, so an ensemble
      fitted on `rotamer_entropy` would have served its numbers under `preorg_rmsd` -- which
      goes live the moment J12 makes one round fit more than one property;
    - a predictor that embeds with `pocket-geom-1` while the weights were fitted on
      `standin-1` feeds the model nine real columns it has never seen. Nothing in the
      arithmetic complains; the numbers are simply wrong.

    A payload `embed` refuses raises out of the stream, which `streams.serve_requests` turns
    into a failed response for that request alone. That is the right blast radius: one client
    sent something unfeaturisable, and the other two surrogates keep serving.

    **A manifest declaring `corpus_size == 0` is served as a prior and returns first**, before
    any of the above. See `_prior_predictor`.
    """
    # **A version with no corpus is a prior, and it branches BEFORE anything else.** Ahead of
    # `load_state` so it imports no torch -- a prior's stream task holds a concurrent-task slot
    # and should not also hold a CUDA context -- and ahead of the featuriser check, which has
    # nothing to check: a flat prior reads no features, so its manifest names no featuriser and
    # there is no pair to compare. `asteer.promotion` admits such a version only under a
    # campaign's declared `allow_prior_model`, so nothing reaches here by accident.
    if getattr(manifest, "corpus_size", None) == 0:
        return _prior_predictor(version_dir)

    from asteer.features import embed, featuriser_for_model  # noqa: PLC0415

    ensemble = load_state(version_dir, manifest)

    # The model id from the manifest when there is one, and otherwise from the registry's own
    # layout, `<root>/<model_id>/v<n>`. **Not `from streams import MODEL_B`**: that resolves
    # only when the example directory is on `sys.path`, which is true when the wrapper runs
    # as a script and false everywhere else -- and nothing exercised this function until J8's
    # tests, so it had never been found.
    model_id = getattr(manifest, "model_id", "") or os.path.basename(
        os.path.dirname(os.path.abspath(version_dir))
    )
    featuriser = featuriser_for_model(model_id)

    # The properties this version regresses on, READ FROM THE WEIGHTS. Three regressions
    # sharing a corpus, not one multi-output head -- which ones a version holds is a fact
    # about the fit, not about the driver's import.
    props = ensemble.properties
    if not props:
        raise ValueError(
            f"{version_dir} holds a bundle that names no property. Serving it would mean "
            "choosing a key for it here, which is the defect J8 removed. Refit the round."
        )
    # **R2b commit 2 moved this check, and the move is the episode.** A version used to have
    # to hold EVERY served property, because it was the thing that answered a score request
    # and a payload missing a metric fails `metrics_reported`. Since the split a version holds
    # exactly one property on purpose, and the four-metric contract is a statement about the
    # MERGE that `PreorgScoreAgent` performs across the promoted versions -- which is where it
    # is now checked. What is still refused here is a version serving a property that is not
    # Model B's at all, because that is the one error no merge can detect.
    foreign = [p for p in props if p not in SERVED_PROPERTIES]
    if foreign:
        raise ValueError(
            f"{version_dir} holds {foreign}, which {model_id} does not serve. Serving it "
            f"would report that number under one of {list(SERVED_PROPERTIES)}'s names, and "
            "the arithmetic would not complain (J8)."
        )
    missing_scale = [p for p in props if p not in ensemble.scale]
    if missing_scale:
        raise ValueError(
            f"{version_dir} carries no corpus scale for {missing_scale}, so "
            f"{DERIVED_PROPERTY!r} cannot be z-scored against it. The risk is a judgement "
            "over three quantities with different units; without their scale it is a number "
            "with a unit nobody wrote down (J12, decision L2)."
        )
    if not ensemble.featuriser:
        raise ValueError(
            f"{version_dir} holds an ensemble that does not name the featuriser its inputs "
            "came from, so there is no way to tell whether it matches the one this stream "
            "embeds with. Written before J8; refit the round."
        )
    if ensemble.featuriser != featuriser.name:
        raise ValueError(
            f"{version_dir} was fitted with featuriser {ensemble.featuriser!r} and "
            f"{model_id} now embeds with {featuriser.name!r} ({featuriser.width} columns). "
            "Serving it would feed the model inputs it has never seen, and the arithmetic "
            "would not complain. Refit the round against the current featuriser, or promote "
            "a version that was."
        )

    def predict(features):
        row = embed(features, featuriser=featuriser)
        means, sigmas = ensemble([row])
        value = {prop: means[prop][0] for prop in props}
        sigma = {prop: sigmas[prop][0] for prop in props}
        # **The z-scores, which are what a merge point combines** (R2b commit 2). A client
        # cannot standardise a prediction it did not fit -- the centre and spread are facts
        # about this fit -- so the version serves `z:<property>` and
        # `asteer.risk.combine_risk` only combines. This is also what lets the risk be
        # computed when one property comes from a promoted version and the other from the
        # prior, which is the user's decision (i) of 2026-12-15.
        from asteer.risk import z_key  # noqa: PLC0415

        for prop in props:
            zk = z_key(prop)
            value[zk], sigma[zk] = ensemble.z_of(prop, value[prop], sigma[prop])
        # **The risk is derived at the MERGE now, not here**, because no per-property version
        # holds both quantities. A version that happens to hold every served property still
        # derives it, so a single-version deployment keeps working and the legacy v1-v5
        # bundles stay readable.
        if all(p in props for p in SERVED_PROPERTIES):
            value[DERIVED_PROPERTY], sigma[DERIVED_PROPERTY] = ensemble.risk(value, sigma)
        # **And what it was computed OVER, beside it** (R2, decision D). The risk changed
        # meaning on 2026-12-15 when `SERVED_PROPERTIES` went from three to two, and the
        # weights rebalanced from 1/3 to 1/2 with no diff because `RISK_WEIGHTS` is empty.
        # Without this a consumer comparing a value from v5 with one from v6 has no way to
        # know they are different quantities -- which is the exact failure `Bundle.risk`'s
        # refusal message names.
        # Decision D: say what the risk was a judgement OVER, because the set shrank from
        # three to two on 2026-12-15 and `RISK_WEIGHTS` being empty rebalanced the weights
        # from 1/3 to 1/2 with no diff -- two different quantities under one name otherwise.
        if DERIVED_PROPERTY in value:
            value[RISK_BASIS_METRIC] = PRIOR_VALUES[RISK_BASIS_METRIC]
        return value, sigma

    return predict


# -- the fit (the only torch in this example) --------------------------------


def torch_ensemble(train: List[Dict[str, Any]], job: Dict[str, Any]) -> Ensemble:
    """A deep ensemble with a heteroscedastic Gaussian head.

    Two uncertainties, and they are different things. The head's `log_var` is **aleatoric** --
    the noise in the measurement itself, which short MD genuinely has. The spread across
    members is **epistemic** -- what the model does not know because nobody measured there. A
    single net reports only the first and reports it confidently, which is the failure this
    model exists to avoid at 20-40 samples.

    `log_var` is clamped. An unclamped NLL on a handful of points drives the variance to zero
    on whatever it fits first and the loss follows it down, which looks like convergence.

    **Two things changed on 2026-12-14 and neither is the clamp** (job `25299408`, then the
    refit that chose between candidates). The clamp was found saturated -- `k` members of five
    pinned at the ceiling, giving aleatoric variance `k * exp(4) / 5` to five significant
    figures and an `sd` 10-80x the residual it described. **The obvious fix was tried and is
    WORSE**: replacing the clamp with a gradient-preserving `sigmoid` took `preorg_rmsd` from
    1 member of 5 pinned to **4 of 5**, with raw outputs running to `+27`, because the clamp's
    zero gradient was *freezing* runaway members where they crossed rather than causing them
    to run.

    So the saturation is a symptom and the cause is upstream of it: **early in training the
    mean is bad, the residuals are genuinely large, and the NLL correctly sends `log_var` to
    the ceiling** -- by the time the mean is good, the variance head is somewhere it cannot
    return from. The fix is therefore to stop it ever going there: **standardise the target**,
    so the residual the variance head must explain is of order 1 rather than of order the
    property's units, and **train the mean alone first**, so it never meets an untrained
    mean's residual at all.

    Measured on v5's corpus, held out: `calibration` went `preorg_rmsd` 0.0158 -> 0.756,
    `rotamer_entropy` 0.0204 -> 0.955, `ligand_rmsf` 0.0006 -> 1.439 -- all three inside the
    gate's `[0.1, 5.0]`, where 1.0 is correct -- and every held-out NLL fell.
    """
    import torch  # noqa: PLC0415

    # The fitted ensemble carries its own provenance, so a predictor never has to assume it.
    job = {**job, "featuriser": _featuriser_for(job)}
    transform = str(job.get("variance_transform") or DEFAULT_VARIANCE_TRANSFORM)

    x = torch.tensor([e["x"] for e in train], dtype=torch.float32)
    y = torch.tensor([e["y"] for e in train], dtype=torch.float32).unsqueeze(-1)

    # **The target is standardised; the features are NOT.** Both halves of that are measured
    # on v5's corpus and the second is the surprising one: standardising `x` as well took
    # `calibration` to 50-111 -- wildly overconfident -- on every property, because
    # `pocket-geom-1` carries near-constant columns and scaling one by its own spread makes a
    # column that says nothing the loudest feature in the vector.
    standardise = bool(job.get("standardise_target", STANDARDISE_TARGET))
    if standardise and len(train) > 1:
        y_centre = float(y.mean())
        y_spread = max(float(y.std(unbiased=False)), SCALE_FLOOR)
    else:
        y_centre, y_spread = 0.0, 1.0
    y = (y - y_centre) / y_spread

    # The mean head trains alone first. See VARIANCE_WARMUP_FRACTION: a variance head that
    # meets a large residual before the mean has learned anything is driven to the ceiling
    # correctly, and then cannot come back.
    epochs = int(job["epochs"])
    warmup = job.get("variance_warmup_epochs")
    warmup = int(epochs * VARIANCE_WARMUP_FRACTION) if warmup is None else int(warmup)
    warmup = max(0, min(warmup, epochs))

    members = _nets(int(x.shape[1]), job)
    for member, net in enumerate(members):
        torch.manual_seed(int(job["seed"]) + member)
        for layer in net:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        optimiser = torch.optim.Adam(net.parameters(), lr=float(job["learning_rate"]))
        for epoch in range(epochs):
            optimiser.zero_grad()
            out = net(x)
            mean = out[:, :1]
            if epoch < warmup:
                # Squared error only. The variance head's output is not read, so it receives
                # no gradient and stays where initialisation put it -- near the middle of the
                # bounds, which on standardised targets is where the answer is.
                loss = ((y - mean) ** 2).mean()
            else:
                log_var = log_var_from(out[:, 1:], transform)
                loss = 0.5 * (log_var + (y - mean) ** 2 / log_var.exp()).mean()
            loss.backward()
            optimiser.step()
        net.eval()
    return Ensemble(members, {**job, "variance_transform": transform,
                              "y_centre": y_centre, "y_spread": y_spread},
                    int(x.shape[1]))


# -- the round ---------------------------------------------------------------


def _featuriser_for(job: Dict[str, Any]) -> str:
    """The featuriser this model embeds with, by model id.

    Resolved inside the task rather than carried from the driver: the driver is constructed
    in the campaign process and imports nothing from asteer (CON-4), and a driver that could
    name a featuriser could name one the model does not use. One helper so the fit and the
    manifest cannot disagree about it -- which is the class of defect J4 exists for.
    """
    from asteer.features import FEATURISER_FOR_MODEL  # noqa: PLC0415

    return FEATURISER_FOR_MODEL.get(str(job.get("model_id") or ""), "")


class Bundle:
    """One round's worth of Model B: an `Ensemble` per property, and the corpus scale.

    **One artifact, not three**, because a version is one promotion decision: three files in a
    version directory would let a reader see two properties served from a version whose third
    never fitted, and `metrics_reported` would fail with the version looking complete.

    The **scale is what makes `induced_fit_risk` derivable at all** (J12). The risk is a
    judgement over three quantities with different units, so it needs each one's corpus mean
    and standard deviation to z-score against -- and those are a fact about the *fit*, not
    about the request, so they travel with the weights. `PreorgScoreAgent` has no access to
    them, which is exactly why decision L2's risk is derived in the stream and not in the
    agent: a risk without a scale is a number with a unit nobody wrote down.
    """

    #: The three weights of the risk combination. **Declared, not fitted**, and a tuple rather
    #: than a parameter so that changing them is a diff somebody reads. There is no
    #: `induced_fit_risk` ground truth anywhere, so a fitted weight would be evidence that is
    #: not there, dressed as a measurement.
    RISK_WEIGHTS: Dict[str, float] = {}

    def __init__(self, ensembles: Dict[str, Any], scale: Dict[str, Any],
                 featuriser: str = "") -> None:
        self.ensembles = dict(ensembles)
        #: property -> (mean, sd) over that property's training rows. `sd` is floored, because
        #: a corpus whose labels are all equal has no scale and a zero divisor would make
        #: every z-score infinite rather than undefined.
        self.scale = {k: (float(v[0]), max(float(v[1]), SCALE_FLOOR))
                      for k, v in scale.items()}
        self.featuriser = str(featuriser)

    @property
    def properties(self) -> List[str]:
        """In the order the round named them, which is the order the metrics are reported."""
        return list(self.ensembles)

    def __call__(self, rows: Sequence[Sequence[float]]
                 ) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
        means: Dict[str, List[float]] = {}
        sigmas: Dict[str, List[float]] = {}
        for prop, ensemble in self.ensembles.items():
            mean, sigma = ensemble(rows)
            means[prop], sigmas[prop] = list(mean), list(sigma)
        return means, sigmas

    def risk(self, means: Dict[str, float], sigmas: Dict[str, float]) -> Tuple[float, float]:
        """`sigmoid(mean(z))` over the three z-scores, and its propagated sigma.

        **All three quantities are minimised**, so a prediction above the corpus mean is a
        pocket that reorganises more than the corpus typically does -- which is what the risk
        is about. A positive mean z therefore means higher risk, and `sigmoid` is what bounds
        it into the [0, 1] the acquisition rule compares against a ceiling.

        The sigma is the sigmoid's derivative times the combined z sigma, which is the
        ordinary first-order propagation and is *declared* as such: it is exact for a linear
        map and an approximation here, and the alternative -- reporting no sigma -- is the one
        thing `acquisition.rank` refuses a candidate for.
        """
        absent = [p for p in SERVED_PROPERTIES if p not in self.ensembles]
        if absent:
            raise ValueError(
                f"{DERIVED_PROPERTY} is the judgement over {list(SERVED_PROPERTIES)} and this "
                f"bundle holds {self.properties}, missing {absent}. A sigmoid over fewer "
                "quantities is a perfectly good number and a different one; giving it this "
                "name is how a metric changes meaning between versions"
            )
        from asteer.risk import combine_risk  # noqa: PLC0415

        z, z_sigma = {}, {}
        for prop in self.ensembles:
            z[prop], z_sigma[prop] = self.z_of(prop, means[prop], sigmas[prop])
        return combine_risk(z, z_sigma, self.RISK_WEIGHTS or None)

    def z_of(self, prop: str, mean: float, sigma: float) -> Tuple[float, float]:
        """This property's standardised prediction, and the sigma of it.

        **This is what a per-property version serves to the merge point** (R2b commit 2). A
        client cannot standardise a prediction it did not fit -- the centre and spread belong
        to the version -- so the version does it and `asteer.risk.combine_risk` only combines.
        """
        from asteer.risk import z_score  # noqa: PLC0415

        centre, spread = self.scale[prop]
        return z_score(mean, sigma, centre, spread)

    def save(self, version_dir: str) -> str:
        import torch  # noqa: PLC0415

        path = os.path.join(version_dir, STATE_NAME)
        torch.save({
            # Keyed by property, so a reader can see which ones a version holds without
            # loading torch modules, and so a missing one is missing by name.
            "ensembles": {
                prop: {"hidden": e.hidden, "n_members": e.n_members,
                       "n_features": e.n_features,
                       # Per property rather than per bundle: a round refitted one property
                       # under a new rule and kept another's weights would otherwise relabel
                       # both. Nothing does that today; the field costs nothing and the
                       # failure it prevents is silent.
                       "variance_transform": e.variance_transform,
                       "y_centre": e.y_centre, "y_spread": e.y_spread,
                       "members": [m.state_dict() for m in e.members]}
                for prop, e in self.ensembles.items()
            },
            "scale": {k: list(v) for k, v in self.scale.items()},
            "featuriser": self.featuriser,
        }, path)
        return STATE_NAME


def run_round(job: Dict[str, Any], *, fit: Optional[Fitter] = None) -> str:
    """Evaluate held out, fit on everything, write the weights, publish unpromoted.

    **The evaluated model and the published model are two different fits, on purpose.** The
    metrics come from a scaffold-cluster holdout and from leave-one-group-out, because a
    number read off the data a model was fitted on is not a measurement. The weights come
    from a final fit on the whole corpus, because throwing away a fifth of twenty labels in
    the model that actually gets served would be paying for honesty twice.

    **The weights land before the manifest.** `ModelRegistry.promoted` is what a stream
    reads, and a version is only visible to `versions()` once its manifest exists -- so
    writing the weights first means no reader can ever see a published version that has none.
    """
    started = time.process_time()
    output_dir = job["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    fitter = fit or torch_ensemble
    properties = [str(p) for p in job.get("properties") or []]
    if not properties:
        raise ValueError(
            f"{job.get('model_id')}: the job names no properties. A round that fitted "
            "whatever happened to be in the corpus would publish a version nobody can say "
            "what it predicts"
        )

    by_property = {prop: [e for e in job["examples"]
                          if str(e.get("property_name") or "") == prop]
                   for prop in properties}
    missing = [p for p, rows in by_property.items() if not rows]
    if missing:
        raise ValueError(
            f"{job.get('model_id')}: the job names {properties} and carries no example for "
            f"{missing}. The driver's `validate` checks this against the corpus; a job that "
            "reaches here without them was built by something else"
        )

    # **One report per property, and since R2b each gets its OWN VERSION.** `_worst_of` used to
    # fold these into one manifest taking the most conservative value of every field, because a
    # version was one promotion decision over several regressions and promoting on the best of
    # them would have served two keys on a third's strength. That was sound while the three were
    # served as one bundle -- and it also made a working model invisible: `ligand_rmsf` reached
    # `logo_r2` 0.686 and was refused on `preorg_rmsd`'s -0.434 (backlog 209). Per-property
    # versions remove the ambiguity at its source instead of guarding it, so `_worst_of` is
    # DELETED rather than taught a mode.
    reports = {prop: evaluate(rows, job, fitter) for prop, rows in by_property.items()}
    report = dict(reports[properties[0]]) if len(properties) == 1 else _merged_shape(reports,
                                                                                    properties)

    weights = "none"
    fitted: Dict[str, Any] = {}
    scale: Dict[str, Any] = {}
    for prop, rows in by_property.items():
        if len(rows) < 2:
            continue
        fitted[prop] = fitter(rows, job)
        ys = [float(e["y"]) for e in rows]
        centre = sum(ys) / len(ys)
        spread = math.sqrt(sum((y - centre) ** 2 for y in ys) / len(ys))
        scale[prop] = (centre, spread)
    if len(fitted) == len(properties) and all(hasattr(m, "save") for m in fitted.values()):
        bundle = Bundle(fitted, scale, featuriser=_featuriser_name(job))
        os.makedirs(_version_dir(job), exist_ok=True)
        weights = bundle.save(_version_dir(job))
    elif fitted:
        # Partial is not a version. Two properties served and a third absent would fail
        # `metrics_reported` -- an integrity failure by the toolkit's own rule -- while the
        # manifest looked complete, so the round publishes metrics and no weights instead.
        report["reason"] = (
            (report.get("reason") or "")
            + f" Fitted {sorted(fitted)} of {properties}; a partial bundle is not published, "
            "because `metrics_reported` requires all four keys and a version missing one "
            "would be an integrity failure wearing a complete manifest."
        ).strip()
        report["validated"] = False
    report["weights"] = weights
    report["per_property"] = reports
    elapsed = time.process_time() - started

    version = _publish(job, report, elapsed)

    # **R2b commit 1: one version per property, under its own id.** The merged version above is
    # still published and is still what `preorg_score` reads -- serving moves in commit 2 -- so
    # the loop is unchanged while the gate starts judging each property on its own evidence.
    # **The transitional duplication is deliberate**: for one commit the same fit is published
    # under three ids, which is the price of changing the gate without stopping serving.
    per_property: Dict[str, int] = {}
    for prop in properties:
        if prop not in fitted or not hasattr(fitted[prop], "save"):
            # **No weights, so no version.** A property that did not fit simply has none,
            # which is how per-property versions answer `Bundle`'s partial-artifact
            # objection -- there is no partially-complete artifact to misread.
            #
            # The `save` guard mirrors the merged path's: a fitter may return something that
            # cannot be written (the tests use one), and publishing a manifest that claims
            # `weights=ensemble.pt` over a directory without one is precisely the integrity
            # failure this commit exists to fix.
            continue
        prop_id = f"{job['model_id']}.{prop}"
        prop_job = {**job, "properties": [prop], "model_id": prop_id}
        # **Its OWN weights, in its own directory.** Commit 1 published a manifest saying
        # `weights=ensemble.pt` over a directory that had none -- exactly the integrity
        # failure `Bundle`'s docstring warns about, a version looking complete and serving
        # nothing. A per-property version now carries a one-property bundle: that ensemble
        # and that property's scale, which is what lets it serve its own z-score.
        prop_dir = _version_dir(prop_job)
        os.makedirs(prop_dir, exist_ok=True)
        prop_weights = Bundle({prop: fitted[prop]}, {prop: scale[prop]},
                              featuriser=_featuriser_name(job)).save(prop_dir)
        prop_report = {**reports[prop], "weights": prop_weights,
                       "per_property": {prop: reports[prop]}}
        per_property[prop_id] = _publish(
            prop_job, prop_report, elapsed, model_id=prop_id, trained_on=prop)
    report["per_property_versions"] = per_property

    with open(os.path.join(output_dir, "metrics.json"), "w") as fh:
        json.dump({**report, "version": version,
                   "train_seconds_cpu": elapsed}, fh, indent=2)
    # Last, and after the manifest is on disk. The manager polls for this.
    with open(os.path.join(output_dir, TRAIN_COMPLETE_MARKER), "w") as fh:
        fh.write(str(version))
    return output_dir


def _merged_shape(reports: Dict[str, Dict[str, Any]], order: Sequence[str]) -> Dict[str, Any]:
    """One report from several: the **most conservative** value of each field.

    **This was `_worst_of`, and R2b retired what it was FOR.** Nothing is gated on its output
    any more -- the gate reads the per-property versions. It survives only to keep the legacy
    merged version's manifest the shape it has always been, for the one commit before serving
    moves, and goes with it. **Do not gate anything on this.**

    Worst and not mean, for the reason the loop above gives: a mean would let a strong
    regression carry a weak one past the gate, and the three keys are read separately by
    clients who have no way to know which one the number came from. So the NLL is the highest,
    the calibration the furthest from 1, `logo_r2` the lowest, the counts the smallest, and
    `validated` is an AND -- a version is validated when every property it serves is.
    """
    out: Dict[str, Any] = dict(reports[order[0]])
    for prop in order[1:]:
        other = reports[prop]
        for key, pick in (("nll", max), ("logo_r2", min),
                          ("holdout_n", min), ("n_groups", min), ("n_holdout_groups", min)):
            a, b = out.get(key), other.get(key)
            out[key] = b if a is None else (a if b is None else pick(a, b))
        # Calibration is a mean squared z-score, so 1.0 is right and either side is wrong:
        # the worst is the one furthest from it, which neither max nor min expresses.
        a, b = out.get("calibration"), other.get("calibration")
        if a is None or (b is not None and abs(b - 1.0) > abs(a - 1.0)):
            out["calibration"] = b
        out["validated"] = bool(out.get("validated")) and bool(other.get("validated"))
    reasons = [f"{p}: {reports[p]['reason']}" for p in order if reports[p].get("reason")]
    out["reason"] = " | ".join(reasons)
    return out


def _featuriser_name(job: Dict[str, Any]) -> str:
    from asteer.features import FEATURISER_FOR_MODEL  # noqa: PLC0415

    return str(FEATURISER_FOR_MODEL.get(str(job.get("model_id") or "")) or "")


def _registry(job: Dict[str, Any]):
    from asteer.registry import ModelRegistry  # noqa: PLC0415

    return ModelRegistry(job["registry_root"])


def _next_version(job: Dict[str, Any]) -> int:
    existing = _registry(job).versions(job["model_id"])
    return (max(existing) + 1) if existing else 0


def _version_dir(job: Dict[str, Any]) -> str:
    return str(_registry(job).version_dir(job["model_id"], _next_version(job)))


def _publish(job: Dict[str, Any], report: Dict[str, Any], elapsed: float,
             *, model_id: str = "", trained_on: str = "") -> int:
    """Write `v{N}` through `asteer.registry`, **unpromoted**.

    Only the controller flips the promoted pointer (CON-6). A trainer that promoted its own
    version would be the only reader of its own evidence.
    """
    import datetime  # noqa: PLC0415

    from asteer.contracts import ModelManifest  # noqa: PLC0415
    from asteer.registry import ModelRegistry  # noqa: PLC0415

    registry = ModelRegistry(job["registry_root"])
    # **R2b: a per-property version is published under its OWN id**, so it gets its own version
    # sequence and its own promoted pointer. `_next_version` reads the registry, so passing the
    # id through is the whole of it -- `asteer.registry` is keyed on `model_id` end to end and
    # needed no change at all.
    model_id = model_id or job["model_id"]
    version = _next_version({**job, "model_id": model_id})
    manifest = ModelManifest(
        model_id=model_id,
        version=version,
        trained_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        corpus_size=int(job["corpus_size"]),
        git_sha=str(job.get("git_sha") or ""),
        parent_version=job.get("parent_version"),
        nll=report["nll"],
        calibration=report["calibration"],
        logo_r2=report["logo_r2"],
        holdout_n=report["holdout_n"],
        # The HOLDOUT group count, not the corpus one. J2 measured why: an honest clustering
        # of this data is 2,487 singletons out of 2,508 groups, so a corpus-wide count clears
        # the gate's bar of four for free while the grouped fold may average over one.
        n_holdout_groups=report["n_holdout_groups"],
        featuriser=_featuriser_for(job),
        # **Every property this round fitted**, comma-joined. The gate splits it and requires
        # each one to be a property this model may serve (asteer J12): a version that fitted
        # two of its own and one of somebody else's is not promotable on the strength of the
        # two, because `preorg_score`'s clients read each key as its own quantity.
        # One property for a per-property version, which is what lets the gate judge it on its
        # own evidence instead of on its weakest sibling's.
        trained_on=trained_on or ",".join(str(p) for p in job["properties"]),
        min_holdout_n=int(job["min_holdout_n"]),
        min_effect_size=float(job["min_effect_size"]),
        # CPU wall clock, as what it is. Never converted into a GPU-hour (backlog item 48).
        train_seconds_cpu=elapsed,
        promoted=False,
        notes=" ".join(filter(None, [
            str(job.get("notes") or ""),
            f"properties={'+'.join(str(p) for p in job['properties'])}",
            # **What `induced_fit_risk` was computed OVER, by name** (R2, decision D). Not
            # the same question as `properties=` above: that is what the round FITTED, this
            # is what the derived metric is a judgement over, and a round may fit more than
            # it serves. Recorded because the set shrank from three to two on 2026-12-15 and
            # the weights rebalanced from 1/3 to 1/2 with no diff -- so a reader comparing a
            # risk across versions needs the version to say which quantity it is.
            f"risk_basis={'+'.join(str(p) for p in SERVED_PROPERTIES)}",
            # Both counts, because they answer different questions and J2 showed how far
            # apart they can be: how many clusters the corpus has, and how many the grouped
            # fold actually held out.
            f"groups={report['n_groups']}",
            f"holdout_groups={report['n_holdout_groups']}",
            # What a stream will find in this version's directory. "none" is the honest
            # answer for a round that produced no model, and is what item 52 was about.
            f"weights={report.get('weights', 'none')}",
            report["reason"],
        ])).strip(),
    )
    registry.publish(manifest)
    return version


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="path to the job JSON")
    args = parser.parse_args(argv)
    with open(args.job) as fh:
        job = json.load(fh)
    run_round(job)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
