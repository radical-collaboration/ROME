"""Whether `pocket-geom-1` carries `preorg_rmsd` at all, measured rather than argued.

**This probe changes nothing and proposes no mechanism.** S3's whole discipline is that the
instrument lands and is read before anything is fixed, because this project has now written
three post-hoc mechanisms into code and measured no effect from any of them -- [183]'s two, and
R3's gradient-preserving `sigmoid`, which was refuted by R3's own instrument when it took
`preorg_rmsd` from one pinned member to four of five.

**The question, and the reason it is answerable now.** `preorg_rmsd` reads `logo_r2` -0.434
against a noise ceiling of 0.905, so unlike `rotamer_entropy` (ceiling 0.373, dropped in R2)
there is real room. Three things could be wrong and they are not distinguished by that number:

* the **features** -- the nine columns do not carry this target;
* the **target** -- it is not a design-level quantity, so no design-level vector predicts it;
* the **trainer** -- the signal is there and the fit loses it.

**A ladder of baselines separates them, and one control is already in hand.** `ligand_rmsf`
reaches +0.686 from the SAME rows, the SAME nine columns and the SAME fit, so whatever is wrong
is specific to this target rather than generic to the featuriser, the corpus size or the
trainer. That is evidence and this probe prints it beside everything else rather than leaving it
as an assumption.

**Every number here is the gate's own `logo_r2`**, because every fitter goes through the
SHIPPED `evaluate` via `preorg_variance.logo_report` -- the same leave-one-group-out folds, the
same scaffold split, the same `_r2`. A probe that computed its own would be measuring a
different quantity at the moment somebody needed to trust it. Nothing about the architecture,
the split or the metrics is re-implemented here; the baselines are the only new code, and they
are closed-form.

**How to read the ladder** (decided before the run, in the episode doc):

* **ridge >= 0 while the ensemble is -0.434** -> the features carry it and the trainer loses
  it. A trainer finding.
* **nothing beats the mean, ridge included** -> the features do not carry this target. That is
  a successful outcome of this probe, not a failure of it.
* **the target's variance is overwhelmingly within-group** -> the quantity is not predictable
  from a design-level vector however good the features.

Usage::

    python3 probes/preorg_signal.py --job .../v5/job.json --out /somewhere

**Not `python -I`**: `-I` implies `-E` and ignores `PYTHONPATH`, so the probe would import a
different `asteer` than the one under test. It prints `asteer.__file__` for that reason.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROME_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
if _ROME_ROOT not in sys.path:
    sys.path.insert(0, _ROME_ROOT)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402

from examples.impress.small_molecule_binding.preorg_train_wrapper import (  # noqa: E402
    evaluate,
    scaffold_split,
    torch_ensemble,
)

# **Reused, not re-derived.** `logo_report` runs a fitter through the shipped `evaluate`, and
# `_relative_gap` is R3's reproduction check. Importing them is what keeps this probe and that
# one answering the same question in the same units.
from preorg_variance import FIT_RULES, _relative_gap, logo_report  # noqa: E402

#: What a replayed `logo_r2` must match to count as reproducing the published one. The fit is
#: deterministic by construction (`manual_seed(seed + member)` and an explicit
#: `reset_parameters()`); this allows only for float32 reduction order differing with the
#: thread count. Same constant and same reasoning as `preorg_variance`.
REPRODUCTION_TOLERANCE = 1e-6

#: Ridge penalty for the closed-form baselines. **Not tuned, and deliberately not tuned**: a
#: penalty fitted on this corpus would be a model selected on the data it is judged on, which
#: is the failure `scaffold_split` exists to prevent. It is small enough to be a numerical
#: guard on a 9-column normal equation rather than a modelling choice.
RIDGE_PENALTY = 1e-6


class _Constant:
    """Predicts the training mean, with the training spread as its sigma.

    **This is the definition of `logo_r2 = 0`**, give or take the fold structure: `_r2` is
    computed against the pooled held-out truth's own mean, while this predicts each fold's
    TRAINING mean, so a corpus with real between-group structure scores slightly below zero
    here. That difference is the point rather than an artefact -- it is how much a model is
    penalised for not knowing which group it is in.
    """

    def __init__(self, ys: Sequence[float]) -> None:
        self.mean = float(np.mean(ys)) if len(ys) else 0.0
        self.sd = float(np.std(ys)) if len(ys) else 1.0
        if not self.sd > 0:
            self.sd = 1e-6

    def __call__(self, rows: Sequence[Sequence[float]]) -> Tuple[List[float], List[float]]:
        return [self.mean] * len(rows), [self.sd] * len(rows)


class _Ridge:
    """Closed-form ridge on selected columns, with a constant sigma from the training residual.

    **The sigma is honest rather than flattering**: it is the training residual spread, which
    is what a least-squares fit actually knows about its own uncertainty. It is reported so
    that `nll` and `calibration` are computable beside `logo_r2`, and it is not the quantity
    this probe is about -- R3 already measured the variance head.
    """

    def __init__(self, xs: Sequence[Sequence[float]], ys: Sequence[float],
                 columns: Optional[Sequence[int]] = None) -> None:
        x = np.asarray(xs, dtype=float)
        y = np.asarray(ys, dtype=float)
        self.columns = list(range(x.shape[1])) if columns is None else list(columns)
        x = x[:, self.columns]
        # Centre and scale each column, because `pocket-geom-1`'s nine span 0.01 to 22.9 and a
        # single ridge penalty across raw columns would penalise them wildly unequally. R3
        # measured that standardising the INPUT hurts the ensemble's calibration; that is a
        # statement about the variance head, not about a least-squares mean, and this is a
        # different estimator.
        self.centre = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale <= 0] = 1.0
        z = (x - self.centre) / self.scale
        z1 = np.hstack([z, np.ones((z.shape[0], 1))])
        gram = z1.T @ z1 + RIDGE_PENALTY * np.eye(z1.shape[1])
        self.beta = np.linalg.solve(gram, z1.T @ y)
        resid = y - z1 @ self.beta
        self.sd = float(np.std(resid)) or 1e-6

    def __call__(self, rows: Sequence[Sequence[float]]) -> Tuple[List[float], List[float]]:
        x = np.asarray(rows, dtype=float)[:, self.columns]
        z = (x - self.centre) / self.scale
        z1 = np.hstack([z, np.ones((z.shape[0], 1))])
        mean = (z1 @ self.beta).tolist()
        return [float(m) for m in mean], [self.sd] * len(mean)


def _constant_fit(train: Sequence[Dict[str, Any]], _job: Dict[str, Any]) -> _Constant:
    return _Constant([float(e["y"]) for e in train])


def _ridge_fit(columns: Optional[Sequence[int]]):
    def fit(train: Sequence[Dict[str, Any]], _job: Dict[str, Any]) -> _Ridge:
        return _Ridge([e["x"] for e in train], [float(e["y"]) for e in train], columns)
    return fit


def _ladder_rung(rows: List[Dict[str, Any]], job: Dict[str, Any], fit) -> Dict[str, Any]:
    """One rung, through the SHIPPED `evaluate`, so the number is the gate's own."""
    report = evaluate(list(rows), job, fit)
    return {k: report.get(k) for k in
            ("logo_r2", "nll", "calibration", "holdout_n", "n_holdout_groups")}


def variance_within_and_between(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """How much of the target's spread is BETWEEN scaffold groups rather than within them.

    **This is the target candidate stated as a number.** A design-level feature vector can only
    ever explain between-group variance under a leave-one-group-out split: every row of a held
    out group gets the same prediction, so within-group spread is unexplainable by
    construction. If almost all of the variance is within-group, `logo_r2` is bounded near zero
    whatever the features are, and no featuriser can fix it.

    The ratio reported is the **between-group share**, which is the conventional ICC shape:
    `var(group means) / total var`. It is an upper bound on what any design-level model can
    reach under this split, and it is reported beside the noise ceiling for that reason.
    """
    by_group: Dict[str, List[float]] = {}
    for e in rows:
        by_group.setdefault(str(e.get("group") or ""), []).append(float(e["y"]))
    ys = np.asarray([float(e["y"]) for e in rows], dtype=float)
    if ys.size < 2 or len(by_group) < 2:
        return {"measured": False,
                "reason": "needs at least two groups and two rows to divide a variance"}
    grand = float(ys.mean())
    total = float(((ys - grand) ** 2).sum())
    between = float(sum(len(v) * (float(np.mean(v)) - grand) ** 2 for v in by_group.values()))
    within = total - between
    return {
        "measured": True,
        "n_groups": len(by_group),
        "n_rows": int(ys.size),
        "total_variance": total / ys.size,
        "between_group_share": between / total if total > 0 else float("nan"),
        "within_group_share": within / total if total > 0 else float("nan"),
        "sd": float(ys.std()),
    }


def feature_association(rows: Sequence[Dict[str, Any]], columns: Sequence[str]) -> List[Dict]:
    """Per-feature correlation with the target, **overall and within scaffold groups**.

    The within-group figure is the one to read. A column that tracks the target only across
    groups may be tracking the scaffold rather than the physics, and under leave-one-group-out
    that is precisely the signal the split removes -- so a feature can look informative in a
    pooled correlation and contribute nothing to `logo_r2`.
    """
    x = np.asarray([e["x"] for e in rows], dtype=float)
    y = np.asarray([float(e["y"]) for e in rows], dtype=float)
    groups = np.asarray([str(e.get("group") or "") for e in rows])

    def corr(a: np.ndarray, b: np.ndarray) -> Optional[float]:
        if a.size < 3 or float(a.std()) <= 0 or float(b.std()) <= 0:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    out: List[Dict[str, Any]] = []
    for j in range(x.shape[1]):
        # Within-group: centre both the column and the target inside each group, then pool.
        # Pooling the centred values rather than averaging per-group correlations keeps a
        # two-row group from carrying the same weight as a ten-row one.
        xs_c, ys_c = [], []
        for g in set(groups.tolist()):
            m = groups == g
            if m.sum() < 2:
                continue
            xs_c.extend((x[m, j] - x[m, j].mean()).tolist())
            ys_c.extend((y[m] - y[m].mean()).tolist())
        out.append({
            "column": columns[j] if j < len(columns) else f"col{j}",
            "pooled_r": corr(x[:, j], y),
            "within_group_r": corr(np.asarray(xs_c), np.asarray(ys_c)) if xs_c else None,
            "sd": float(x[:, j].std()),
            "constant": bool(float(x[:, j].std()) <= 0),
        })
    return out


def ladder_for(rows: List[Dict[str, Any]], job: Dict[str, Any], published: Dict[str, Any],
               fit_rule: Dict[str, Any], columns: Sequence[str]) -> Dict[str, Any]:
    """The whole ladder for one property, plus the two structural read-outs."""
    n_features = len(rows[0]["x"]) if rows else 0
    rungs: Dict[str, Any] = {}
    rungs["corpus_mean"] = _ladder_rung(rows, job, _constant_fit)

    per_feature: List[Dict[str, Any]] = []
    for j in range(n_features):
        rung = _ladder_rung(rows, job, _ridge_fit([j]))
        rung["column"] = columns[j] if j < len(columns) else f"col{j}"
        per_feature.append(rung)
    best = max((r for r in per_feature if r.get("logo_r2") is not None),
               key=lambda r: r["logo_r2"], default=None)
    rungs["best_single_feature"] = best
    rungs["ridge_all_features"] = _ladder_rung(rows, job, _ridge_fit(None))

    # The shipped fit, last, and the one S3-1 is about.
    ensemble = logo_report(rows, job, "clamp", fit_rule)
    rungs["shipped_ensemble"] = ensemble

    pub_logo = (published or {}).get("logo_r2")
    gap = _relative_gap(ensemble.get("logo_r2"), pub_logo)
    return {
        "n_rows": len(rows),
        "rungs": rungs,
        "per_feature": per_feature,
        "published_logo_r2": pub_logo,
        "logo_r2_relative_gap": gap,
        "reproduced": (gap is not None and gap <= REPRODUCTION_TOLERANCE),
        "variance_structure": variance_within_and_between(rows),
        "feature_association": feature_association(rows, columns),
        "noise_ceiling": _noise_ceiling(rows),
    }


def _noise_ceiling(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """`1 - (median label sigma / target sd)^2`: the best `r2` any model could reach.

    R1 measured these and this recomputes rather than quoting, so the ladder is read against a
    ceiling derived from the same rows it is fitted on.
    """
    ys = [float(e["y"]) for e in rows]
    sigmas = sorted(float(e.get("sigma") or 0.0) for e in rows if e.get("sigma") is not None)
    if len(ys) < 2 or not sigmas:
        return {"measured": False, "reason": "needs label sigmas and at least two rows"}
    sd = float(np.std(ys))
    med = sigmas[len(sigmas) // 2]
    if sd <= 0:
        return {"measured": False, "reason": "the target does not vary"}
    return {"measured": True, "target_sd": sd, "median_label_sigma": med,
            "ceiling": 1.0 - (med / sd) ** 2}


def _fmt(value: Any, places: int = 4, width: int = 10) -> str:
    if value is None:
        return "-".rjust(width)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "nan".rjust(width)
    if isinstance(value, float):
        return f"{value:{width}.{places}f}"
    return str(value).rjust(width)


def render(result: Dict[str, Any]) -> str:
    """The read-out, ordered so the reproduction gate is read before anything it gates."""
    import asteer  # noqa: PLC0415

    out: List[str] = []
    add = out.append
    add("=" * 78)
    add("S3: does pocket-geom-1 carry preorg_rmsd?  (instrument only -- changes nothing)")
    add("=" * 78)
    add(f"job        : {result['job']}")
    add(f"published  : {result['published_from'] or '(none found -- nothing to reproduce)'}")
    add(f"model_id   : {result['model_id']}")
    add(f"featuriser : {result['featuriser']}  ({len(result['columns'])} columns)")
    add(f"fit rule   : {result['fit_rule']}")
    add(f"asteer     : {os.path.dirname(os.path.abspath(asteer.__file__))}")
    add("")

    # -- S3-1 first, because it gates everything below it ---------------------
    add("S3-1  REPRODUCTION -- the published logo_r2, refitted here")
    add(f"  {'property':<22}{'published':>12}{'replayed':>12}{'rel gap':>12}  verdict")
    # **The gate ranges over the properties that HAVE a published value, and no others.**
    # The job on disk is v5's and still names `rotamer_entropy`, which R2 dropped as a target
    # and episode A retired from publication -- so there is nothing for it to reproduce
    # AGAINST. Counting it made the first run of this probe print "S3-1 NOT MET" under a table
    # in which every published number matched to the last digit. A gate that fails on the
    # absence of a comparison is not measuring reproduction.
    judged = {p: r for p, r in result["per_property"].items()
              if r["published_logo_r2"] is not None}
    all_reproduced = bool(judged) and all(r["reproduced"] for r in judged.values())
    for prop, r in result["per_property"].items():
        shipped = r["rungs"]["shipped_ensemble"].get("logo_r2")
        ok = r["reproduced"]
        verdict = "OK" if ok else (
            "not a target -- nothing published to reproduce"
            if r["published_logo_r2"] is None else "DIFFERS -- do not read below")
        add(f"  {prop:<22}{_fmt(r['published_logo_r2'], 4, 12)}{_fmt(shipped, 4, 12)}"
            f"{_fmt(r['logo_r2_relative_gap'], 2, 12)}  {verdict}")
    add("")
    if all_reproduced:
        add(f"  S3-1 MET: every published property reproduces ({', '.join(judged)}).")
    elif not judged:
        add("  *** S3-1 CANNOT BE JUDGED: no property carried a published value, so there is")
        add("  *** nothing to reproduce. Pass --published pointing at a round's metrics.json.")
    else:
        add("  *** S3-1 NOT MET. The ladder below describes a model that is not the published")
        add("  *** one, so by this episode's own rule none of it is read.")
    add("")

    # -- the ladder ----------------------------------------------------------
    add("S3-2  THE LADDER -- every rung through the shipped evaluate, same LOGO folds")
    for prop, r in result["per_property"].items():
        ceiling = r["noise_ceiling"]
        add("")
        add(f"  {prop}   ({r['n_rows']} rows, noise ceiling "
            f"{_fmt(ceiling.get('ceiling'), 3, 6).strip() if ceiling.get('measured') else '?'})")
        add(f"    {'rung':<26}{'logo_r2':>10}{'nll':>10}{'calib':>10}"
            f"{'holdout_n':>11}{'groups':>8}")
        order = [("corpus mean", "corpus_mean"),
                 ("best single feature", "best_single_feature"),
                 ("ridge, all features", "ridge_all_features"),
                 ("shipped ensemble", "shipped_ensemble")]
        for label, key in order:
            rung = r["rungs"].get(key)
            if not rung:
                add(f"    {label:<26}{'-':>10}  (no rung)")
                continue
            tail = ""
            if key == "best_single_feature" and rung.get("column"):
                tail = f"   {rung['column']}"
            add(f"    {label:<26}{_fmt(rung.get('logo_r2'), 4, 10)}"
                f"{_fmt(rung.get('nll'), 3, 10)}{_fmt(rung.get('calibration'), 3, 10)}"
                f"{_fmt(rung.get('holdout_n'), 0, 11)}{_fmt(rung.get('n_holdout_groups'), 0, 8)}"
                f"{tail}")

        # The reading, stated in the probe so it cannot be decided after the fact.
        mean_r2 = (r["rungs"]["corpus_mean"] or {}).get("logo_r2")
        ridge_r2 = (r["rungs"]["ridge_all_features"] or {}).get("logo_r2")
        best = r["rungs"].get("best_single_feature") or {}
        ens_r2 = (r["rungs"]["shipped_ensemble"] or {}).get("logo_r2")
        best_simple = max((v for v in (ridge_r2, best.get("logo_r2")) if v is not None),
                          default=None)
        if ridge_r2 is None or ens_r2 is None:
            add("    reading: a rung is missing; nothing is concluded")
        elif (best_simple is not None and mean_r2 is not None
                and best_simple <= mean_r2 and ens_r2 <= mean_r2):
            # **Checked FIRST, because it is the binding statement and the first version of
            # this ladder checked it last.** "A simpler model beats the ensemble" was true at
            # the same time and won on order alone, which reported a trainer finding for a
            # property where nothing -- not one column, not nine, not the ensemble -- beats
            # predicting the campaign mean. Both were true; only one of them decides anything.
            add("    reading: NOTHING BEATS THE CORPUS MEAN -- not one column, not nine, not")
            add(f"             the ensemble (best {best_simple:+.4f} vs mean {mean_r2:+.4f}).")
            add("             The FEATURES do not carry this target. Whatever the trainer")
            add("             does differently is downstream of that.")
        elif best_simple is not None and best_simple > 0 and ens_r2 <= 0:
            add(f"    reading: A SIMPLER MODEL BEATS THE ENSEMBLE AND CLEARS ZERO "
                f"({best_simple:+.4f} vs {ens_r2:+.4f}).")
            add("             The features carry this target and the TRAINER is losing it.")
        elif best_simple is not None and ens_r2 is not None and best_simple > ens_r2:
            add(f"    reading: a simpler model beats the ensemble ({best_simple:+.4f} vs "
                f"{ens_r2:+.4f}), but neither clears zero.")
            add("             A trainer finding AND a signal finding; the features are the")
            add("             binding one, since the best linear fit is still no better than")
            add("             the mean.")
        else:
            add(f"    reading: the ensemble is the best rung ({ens_r2:+.4f}); the fit is not")
            add("             what is losing the signal.")

    # -- the two structural read-outs ---------------------------------------
    add("")
    add("TARGET STRUCTURE -- what share of the target varies BETWEEN scaffold groups")
    add("  Under leave-one-group-out every row of a held-out group gets the same prediction,")
    add("  so the between-group share is an UPPER BOUND on what any design-level model can")
    add("  reach, whatever its features.")
    add(f"  {'property':<22}{'groups':>8}{'rows':>7}{'sd':>10}{'between':>10}{'within':>10}")
    for prop, r in result["per_property"].items():
        v = r["variance_structure"]
        if not v.get("measured"):
            add(f"  {prop:<22}  not measured: {v.get('reason')}")
            continue
        add(f"  {prop:<22}{_fmt(v['n_groups'], 0, 8)}{_fmt(v['n_rows'], 0, 7)}"
            f"{_fmt(v['sd'], 4, 10)}{_fmt(v['between_group_share'], 4, 10)}"
            f"{_fmt(v['within_group_share'], 4, 10)}")

    add("")
    add("PER-FEATURE ASSOCIATION -- pooled, and WITHIN scaffold groups")
    add("  The within-group column is the one to read: a feature that tracks the target only")
    add("  across groups is tracking the scaffold, and LOGO removes exactly that.")
    for prop, r in result["per_property"].items():
        add(f"  {prop}")
        add(f"    {'column':<26}{'pooled r':>10}{'within r':>10}{'sd':>12}")
        for f in r["feature_association"]:
            flag = "   CONSTANT" if f["constant"] else ""
            add(f"    {f['column']:<26}{_fmt(f['pooled_r'], 3, 10)}"
                f"{_fmt(f['within_group_r'], 3, 10)}{_fmt(f['sd'], 4, 12)}{flag}")
        # **Which DIRECTION the association runs is the whole question under LOGO**, and the
        # table above states it one column at a time without ever saying it. A held-out group
        # gets one prediction per row, so only association ACROSS groups can be used; a column
        # that tracks the target only WITHIN a scaffold is invisible to this split however
        # strong it is.
        pooled = [abs(f["pooled_r"]) for f in r["feature_association"]
                  if f["pooled_r"] is not None]
        within = [abs(f["within_group_r"]) for f in r["feature_association"]
                  if f["within_group_r"] is not None]
        if pooled and within:
            add(f"    strongest |r|: pooled {max(pooled):.3f}   within-group "
                f"{max(within):.3f}")
            if max(within) > max(pooled) + 0.15:
                add("    -> the features track this target WITHIN a scaffold but NOT across")
                add("       scaffolds, which is precisely the direction LOGO cannot use.")
            elif max(pooled) >= 0.5:
                add("    -> the features track this target ACROSS scaffolds, which is the")
                add("       direction a held-out group needs.")

    add("")
    add("PER-FEATURE LADDER -- one column at a time, same folds")
    for prop, r in result["per_property"].items():
        add(f"  {prop}")
        for rung in sorted(r["per_feature"],
                           key=lambda x: (x.get("logo_r2") is None, -(x.get("logo_r2") or 0))):
            add(f"    {rung.get('column', '?'):<26}{_fmt(rung.get('logo_r2'), 4, 10)}")
    add("")
    return "\n".join(out)


def run(job_path: str, fit_rule: str = "current",
        published_path: str = "") -> Dict[str, Any]:
    """The ladder for every property the job names.

    **`published_path` is separate from the job on purpose.** The job.json on disk is v5's --
    it carries the corpus and the config -- but v5's own `metrics.json` beside it records a
    round fitted by the PRE-R3 trainer over three properties, reading `logo_r2` near -98. The
    number this episode exists to explain is **-0.4339**, which the CURRENT trainer produces
    from that same corpus. Reproducing against the metrics that happen to sit beside the job
    would therefore check the wrong round, and would either fail for the right reason in a way
    that reads as a broken probe, or pass against a model nobody is asking about.
    """
    if fit_rule not in FIT_RULES:
        raise ValueError(f"unknown fit rule {fit_rule!r}; known: {list(FIT_RULES)}")
    with open(job_path) as fh:
        job = json.load(fh)

    metrics_path = published_path or os.path.join(
        os.path.dirname(os.path.abspath(job_path)), "metrics.json")
    published: Dict[str, Any] = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as fh:
            published = (json.load(fh) or {}).get("per_property") or {}

    # `featuriser_for_model` returns the Featuriser ITSELF, not its name -- so there is no
    # second lookup to do, and the first version of this line did one and raised with the
    # whole dataclass as the key.
    from asteer.features import featuriser_for_model  # noqa: PLC0415

    featuriser = featuriser_for_model(str(job.get("model_id") or ""))
    columns = list(featuriser.columns)

    properties = [str(p) for p in job.get("properties") or []]
    per_property = {}
    for prop in properties:
        rows = [e for e in job["examples"]
                if str(e.get("property_name") or "") == prop]
        if not rows:
            continue
        per_property[prop] = ladder_for(rows, job, published.get(prop) or {},
                                        FIT_RULES[fit_rule], columns)

    return {
        "job": os.path.abspath(job_path),
        "published_from": os.path.abspath(metrics_path) if os.path.exists(metrics_path) else "",
        "model_id": job.get("model_id"),
        "featuriser": featuriser.name,
        "columns": columns,
        "fit_rule": fit_rule,
        "per_property": per_property,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__ or "")
    parser.add_argument("--job", required=True,
                        help="a round's job.json, beside the metrics.json it published")
    parser.add_argument("--fit-rule", default="current", choices=list(FIT_RULES),
                        help="'current' replays the trainer as it stands (the default, and "
                             "what produced -0.434); 'published' is how v1-v5 were fitted")
    parser.add_argument("--published", default="",
                        help="the metrics.json to reproduce against. Defaults to the one "
                             "beside the job, which for a v5 job is the PRE-R3 round -- pass "
                             "a current round's metrics.json to check the -0.4339 number")
    parser.add_argument("--out", default="", help="directory for signal.json and signal.txt")
    args = parser.parse_args(list(argv) if argv is not None else None)

    result = run(args.job, args.fit_rule, args.published)
    text = render(result)
    print(text)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "signal.json"), "w") as fh:
            json.dump(result, fh, indent=2, default=str)
        with open(os.path.join(args.out, "signal.txt"), "w") as fh:
            fh.write(text + "\n")
    # **Exit 0 even when the finding is bad news.** The probe succeeds by measuring; a
    # non-zero exit would make a real finding look like a broken run in a job log.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
