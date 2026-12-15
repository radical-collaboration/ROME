"""Where Model B's predicted variance comes from, measured rather than inferred.

**This probe changes nothing and fits nothing the round did not already fit.** It replays a
published round from the `job.json` that round wrote, reproduces that round's own `nll` and
`calibration`, and then reports the quantities the manifest does not carry: the **raw,
pre-clamp `log_var`** each ensemble member emits, how much of it is pinned at a clamp bound,
and how the total variance divides into aleatoric and epistemic.

**Why a replay rather than a load.** `run_round`'s docstring is explicit that *"the evaluated
model and the published model are two different fits, on purpose"*. `nll` and `calibration` come
from a fit on the scaffold holdout's complement, and **that fit is saved nowhere**; `ensemble.pt`
is a final fit on the whole corpus and has no holdout, so it has no calibration. The replay is
deterministic -- `torch_ensemble` seeds `manual_seed(seed + member)` and calls
`reset_parameters()` explicitly -- so reproducing the published numbers is a check that this
probe is looking at the same model, and the first thing it reports.

**If the reproduction fails, nothing below it is read.** An instrument that cannot reproduce the
thing it explains is describing a different model, and saying so is the whole of its value in
that case.

Everything is imported from `preorg_train_wrapper`: the architecture, the fitter, the split and
the two metrics. A second copy of the forward pass is the failure `_nets`' own docstring names --
*"how a checkpoint comes to load into the wrong shape and still produce finite numbers"*.

Usage::

    python3 -I probes/preorg_variance.py \\
        --job .../checkpoints/pocket_preorg/pocket_preorg/v5/job.json \\
        --version-dir .../registry/pocket_preorg/v5

`--version-dir` is optional; without it the served-weights section is reported as not asked for
rather than silently skipped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROME_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
if _ROME_ROOT not in sys.path:
    sys.path.insert(0, _ROME_ROOT)

from examples.impress.small_molecule_binding.preorg_train_wrapper import (  # noqa: E402
    LOG_VAR_BOUNDS,
    VARIANCE_TRANSFORMS,
    _calibration,
    _gaussian_nll,
    evaluate,
    load_state,
    log_var_from,
    scaffold_split,
    torch_ensemble,
)

#: Imported, never retyped: a probe reporting against a bound the code does not use is a probe
#: reporting about a different model.
LOG_VAR_LO, LOG_VAR_HI = LOG_VAR_BOUNDS

#: How close to a bound counts as pinned. Under `clamp` a saturated member sits exactly ON the
#: bound and an equality test suffices; under `sigmoid` it approaches asymptotically and never
#: arrives, so an equality test would read every member as healthy however saturated it was.
#: **The measure has to work for both rules or it cannot compare them**, which is the whole
#: point of running this probe after the fix as well as before.
PINNED_WITHIN = 0.1

#: The two fits this probe can replay, named so the output says which one it ran.
#:
#: **`published` is not a legacy toggle for its own sake**: it is what makes the reproduction
#: check possible at all after the trainer changed. v1-v5 were fitted on a raw target with no
#: warm-up, so replaying them under today's rule produces a different model and the published
#: numbers would look wrong when they are merely old. Keeping both lets the probe prove it is
#: looking at the published model AND measure what the fix did, in one run.
FIT_RULES = {
    "published": {"standardise_target": False, "variance_warmup_epochs": 0},
    "current": {},
}

#: What the replayed metrics must match, relative. The fit is deterministic by construction;
#: this allows for float32 reduction order differing with the thread count, and nothing more.
REPRODUCTION_TOLERANCE = 1e-6


# -- small numeric helpers, stdlib only --------------------------------------


def _quantiles(values: Sequence[float]) -> Dict[str, float]:
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 0:
        return {"min": float("nan"), "median": float("nan"), "max": float("nan")}

    def at(fraction: float) -> float:
        return ordered[min(n - 1, max(0, int(round(fraction * (n - 1)))))]

    return {"min": ordered[0], "p25": at(0.25), "median": at(0.5),
            "p75": at(0.75), "max": ordered[-1]}


def _spread(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    centre = sum(values) / len(values)
    return math.sqrt(sum((v - centre) ** 2 for v in values) / len(values))


def _relative_gap(got: Optional[float], want: Optional[float]) -> Optional[float]:
    if got is None or want is None:
        return None
    scale = max(abs(float(want)), 1e-12)
    return abs(float(got) - float(want)) / scale


# -- the measurements --------------------------------------------------------


def raw_log_var(members: List[Any], rows: Sequence[Sequence[float]]) -> List[List[float]]:
    """Each member's **pre-clamp** second output over `rows`.

    This is the one quantity nothing in the pipeline records. The clamp is applied inside the
    loss and again at predict time, so a member whose raw value sits outside the bounds is
    frozen -- `torch.clamp` has zero gradient there -- and every artifact downstream shows the
    bound rather than the number that produced it.
    """
    import torch  # noqa: PLC0415

    with torch.no_grad():
        grid = torch.tensor([list(r) for r in rows], dtype=torch.float32)
        return [net(grid)[:, 1].tolist() for net in members]


def variance_split(members: List[Any], rows: Sequence[Sequence[float]], transform: str,
                   y_spread: float = 1.0) -> Dict[str, List[float]]:
    """Aleatoric and epistemic variance per row, split exactly as `Ensemble.__call__` sums them.

    **Only the aleatoric term is clamped.** If the epistemic term dominates, the clamp is not
    where an over-wide sigma comes from, and a fix aimed at the clamp would measure no effect --
    which is the specific mistake this episode is shaped to avoid.
    """
    import torch  # noqa: PLC0415

    with torch.no_grad():
        grid = torch.tensor([list(r) for r in rows], dtype=torch.float32)
        means, variances = [], []
        for net in members:
            out = net(grid)
            means.append(out[:, 0])
            variances.append(log_var_from(out[:, 1], transform).exp())
        stacked = torch.stack(means)
        # **In the data's units**, by the same `y_spread**2` the ensemble applies to its sd.
        # Reported in standardised units these two would be incomparable with the residuals
        # beside them in section 3, which is the comparison the whole table exists for.
        scale = float(y_spread) ** 2
        aleatoric = torch.stack(variances).mean(0) * scale
        epistemic = stacked.var(0, unbiased=False) * scale
        return {"aleatoric": aleatoric.tolist(), "epistemic": epistemic.tolist(),
                "mean": stacked.mean(0).tolist()}


def _map_one(value: float, transform: str) -> float:
    """`log_var_from` for a single Python float, without constructing a tensor."""
    lo, hi = LOG_VAR_LO, LOG_VAR_HI
    if transform == "clamp":
        return min(max(value, lo), hi)
    if transform == "sigmoid":
        return lo + (hi - lo) / (1.0 + math.exp(-value))
    raise ValueError(f"unknown variance transform {transform!r}")


def clamp_report(raw: List[List[float]], transform: str) -> Dict[str, Any]:
    """Per member and pooled: raw `log_var`, and how much of it is pinned against a bound.

    **Pinning is measured on the MAPPED value, not the raw one**, so the number means the same
    thing under either transform. Under `clamp` a saturated member lands exactly on the bound;
    under `sigmoid` it approaches and never arrives, so a test for equality would report a
    thoroughly saturated ensemble as healthy -- and the whole use of this probe after the fix
    is to compare the two.
    """
    def summarise(values: Sequence[float]) -> Dict[str, Any]:
        n = max(len(values), 1)
        mapped = [_map_one(v, transform) for v in values]
        return {
            **_quantiles(values),
            "mapped_median": _quantiles(mapped)["median"],
            "fraction_pinned_high": sum(1 for v in mapped
                                        if v >= LOG_VAR_HI - PINNED_WITHIN) / n,
            "fraction_pinned_low": sum(1 for v in mapped
                                       if v <= LOG_VAR_LO + PINNED_WITHIN) / n,
            "fraction_pinned": sum(1 for v in mapped
                                   if v >= LOG_VAR_HI - PINNED_WITHIN
                                   or v <= LOG_VAR_LO + PINNED_WITHIN) / n,
        }

    pooled: List[float] = []
    members = []
    for index, values in enumerate(raw):
        pooled.extend(values)
        members.append({"member": index, **summarise(values)})
    return {"transform": transform, "per_member": members, "pooled": summarise(pooled)}


def replay_property(rows: List[Dict[str, Any]], job: Dict[str, Any],
                    published: Optional[Dict[str, Any]], transform: str,
                    fit_rule: Dict[str, Any]) -> Dict[str, Any]:
    """One property: refit the holdout's complement exactly as `evaluate` does, then instrument.

    The fit is `torch_ensemble` itself, unmodified and imported, so this cannot drift from what
    a round does. What is added is reading the members afterwards.
    """
    train, holdout = scaffold_split(rows, float(job["holdout_fraction"]))
    if not holdout:
        return {"replayed": False,
                "reason": "no scaffold-cluster split was possible for this property"}

    ensemble = torch_ensemble(train, {**job, "property_name": rows[0].get("property_name"),
                                      "variance_transform": transform, **fit_rule})
    holdout_x = [e["x"] for e in holdout]
    train_x = [e["x"] for e in train]
    truth = [float(e["y"]) for e in holdout]
    mean, sigma = ensemble(holdout_x)

    nll = _gaussian_nll(truth, mean, sigma)
    calibration = _calibration(truth, mean, sigma)
    residual = [abs(t - m) for t, m in zip(truth, mean)]
    split = variance_split(ensemble.members, holdout_x, transform, ensemble.y_spread)
    label_sigmas = sorted(float(e.get("sigma") or 0.0) for e in rows)

    out: Dict[str, Any] = {
        "replayed": True,
        "n_train": len(train),
        "n_holdout": len(holdout),
        "nll": nll,
        "calibration": calibration,
        "published_nll": (published or {}).get("nll"),
        "published_calibration": (published or {}).get("calibration"),
        "nll_relative_gap": _relative_gap(nll, (published or {}).get("nll")),
        "calibration_relative_gap": _relative_gap(
            calibration, (published or {}).get("calibration")),
        "sigma": _quantiles(sigma),
        "abs_residual": _quantiles(residual),
        "median_sd_over_median_residual": (
            _quantiles(sigma)["median"] / max(_quantiles(residual)["median"], 1e-12)),
        "corpus_sd_of_truth": _spread([float(e["y"]) for e in rows]),
        "median_label_sigma": label_sigmas[len(label_sigmas) // 2] if label_sigmas else None,
        "variance_split": {
            "median_aleatoric": _quantiles(split["aleatoric"])["median"],
            "median_epistemic": _quantiles(split["epistemic"])["median"],
            "aleatoric_fraction_of_total": (
                _quantiles(split["aleatoric"])["median"]
                / max(_quantiles(split["aleatoric"])["median"]
                      + _quantiles(split["epistemic"])["median"], 1e-12)),
        },
        "variance_transform": transform,
        "y_centre": ensemble.y_centre,
        "y_spread": ensemble.y_spread,
        "log_var_holdout": clamp_report(raw_log_var(ensemble.members, holdout_x), transform),
        "log_var_train": clamp_report(raw_log_var(ensemble.members, train_x), transform),
    }
    return out


def served_report(version_dir: str, examples_by_property: Dict[str, List[Dict[str, Any]]],
                  ) -> Dict[str, Any]:
    """`ensemble.pt` as it would be served: the final whole-corpus fit, through `load_state`.

    Reported separately from the replay because it is a different fit with no holdout. It is
    the one whose sigma would reach `sigma_preorg` and the FK steering potential on the day a
    version is promoted, which is why it is read at all.
    """
    bundle = load_state(version_dir)
    out: Dict[str, Any] = {"properties": bundle.properties, "featuriser": bundle.featuriser,
                           "per_property": {}}
    for prop, ensemble in bundle.ensembles.items():
        rows = examples_by_property.get(prop) or []
        if not rows:
            out["per_property"][prop] = {"reason": "the job carries no example for it"}
            continue
        xs = [e["x"] for e in rows]
        mean, sigma = ensemble(xs)
        truth = [float(e["y"]) for e in rows]
        residual = [abs(t - m) for t, m in zip(truth, mean)]
        out["per_property"][prop] = {
            "n_rows": len(rows),
            # **The ensemble's OWN stored transform**, not the one the replay was asked for.
            # These weights were fitted under whatever rule their state file names, and a
            # version published before the field existed reads `clamp` by `load_state`'s
            # default -- which is how v1-v5 go on serving what they always served.
            "variance_transform": ensemble.variance_transform,
            "sigma": _quantiles(sigma),
            "abs_residual_in_sample": _quantiles(residual),
            "corpus_sd_of_truth": _spread(truth),
            "log_var": clamp_report(raw_log_var(ensemble.members, xs),
                                    ensemble.variance_transform),
        }
    return out


# -- reporting ---------------------------------------------------------------


def _fmt(value: Any, width: int = 12, places: int = 4) -> str:
    if value is None:
        return "-".rjust(width)
    if isinstance(value, float):
        if value != value:  # NaN
            return "nan".rjust(width)
        if value != 0.0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
            return f"{value:.{places}e}".rjust(width)
        return f"{value:.{places}f}".rjust(width)
    return str(value).rjust(width)


def render(result: Dict[str, Any]) -> str:
    lines: List[str] = []
    add = lines.append
    add("=" * 78)
    add("Model B (pocket_preorg): where the predicted variance comes from")
    add(f"job        : {result['job_path']}")
    add(f"metrics    : {result['metrics_path'] or 'NOT FOUND -- nothing to reproduce against'}")
    add(f"bounds     : log_var in [{LOG_VAR_LO}, {LOG_VAR_HI}], "
        f"so sd is bounded to [{math.exp(LOG_VAR_LO / 2):.4f}, {math.exp(LOG_VAR_HI / 2):.4f}]")
    add(f"transform  : {result['variance_transform']}  (the rule the REPLAY was fitted under; "
        f"served weights carry their own)")
    add(f"fit rule   : {result['fit_rule']}  "
        f"({'as v1-v5 were fitted' if result['fit_rule'] == 'published' else 'the trainer as it stands now'})")
    add(f"pinned     : a mapped log_var within {PINNED_WITHIN} of a bound")
    add("=" * 78)

    add("")
    add("1. REPRODUCTION CHECK -- does this probe see the model the round published?")
    add(f"   tolerance: {REPRODUCTION_TOLERANCE:g} relative")
    add(f"   {'property':<20}{'nll':>12}{'published':>12}{'gap':>12}"
        f"{'calib':>12}{'published':>12}{'gap':>12}")
    for prop, r in result["per_property"].items():
        if not r.get("replayed"):
            add(f"   {prop:<20}NOT REPLAYED: {r.get('reason')}")
            continue
        add(f"   {prop:<20}{_fmt(r['nll'])}{_fmt(r['published_nll'])}"
            f"{_fmt(r['nll_relative_gap'])}{_fmt(r['calibration'])}"
            f"{_fmt(r['published_calibration'])}{_fmt(r['calibration_relative_gap'])}")
    verdict = result["reproduction"]
    add(f"   VERDICT: {verdict['verdict']}")
    # Reproduction and interpretability are different questions. A replay under a different
    # transform does not reproduce the published numbers and is still worth reading; a replay
    # under the SAME transform that does not reproduce them is not.
    if not verdict.get("interpretable", verdict["reproduced"]):
        add("   Nothing below this line is read. An instrument that cannot reproduce the")
        add("   numbers it explains is describing a different model, and that is the finding.")
        return "\n".join(lines)

    add("")
    add("2. RAW, PRE-TRANSFORM log_var ON THE HELD-OUT ROWS -- the mechanism, measured")
    add(f"   {'property':<20}{'raw min':>10}{'raw med':>10}{'raw max':>10}"
        f"{'mapped':>10}{'pin hi':>10}{'pin lo':>10}{'pinned':>10}")
    for prop, r in result["per_property"].items():
        if not r.get("replayed"):
            continue
        p = r["log_var_holdout"]["pooled"]
        add(f"   {prop:<20}{_fmt(p['min'], 10)}{_fmt(p['median'], 10)}{_fmt(p['max'], 10)}"
            f"{_fmt(p['mapped_median'], 10)}"
            f"{_fmt(p['fraction_pinned_high'], 10)}"
            f"{_fmt(p['fraction_pinned_low'], 10)}"
            f"{_fmt(p['fraction_pinned'], 10)}")
    add("")
    add("   per member (held-out rows), so a saturated member is visible beside a healthy one:")
    for prop, r in result["per_property"].items():
        if not r.get("replayed"):
            continue
        add(f"   {prop}")
        for m in r["log_var_holdout"]["per_member"]:
            add(f"     member {m['member']}  raw median {_fmt(m['median'], 10)}  "
                f"mapped {_fmt(m['mapped_median'], 10)}  "
                f"sd {_fmt(math.exp(m['mapped_median'] / 2) * r.get('y_spread', 1.0), 10)}  "
                f"pin hi {_fmt(m['fraction_pinned_high'], 8)}  "
                f"pin lo {_fmt(m['fraction_pinned_low'], 8)}")

    add("")
    add("   per-member sd is in the DATA's units: the nets regress a standardised target,")
    add("   so a raw log_var of 0 means sd = y_spread, not sd = 1.")
    add("")
    add("3. PREDICTED sd AGAINST WHAT IT IS MEANT TO DESCRIBE")
    add(f"   {'property':<20}{'med sd':>12}{'med |res|':>12}{'sd/|res|':>12}"
        f"{'corpus sd':>12}{'label sig':>12}")
    for prop, r in result["per_property"].items():
        if not r.get("replayed"):
            continue
        add(f"   {prop:<20}{_fmt(r['sigma']['median'])}"
            f"{_fmt(r['abs_residual']['median'])}"
            f"{_fmt(r['median_sd_over_median_residual'])}"
            f"{_fmt(r['corpus_sd_of_truth'])}{_fmt(r['median_label_sigma'])}")

    add("")
    add("4. VARIANCE SPLIT -- only the aleatoric term is clamped")
    add(f"   {'property':<20}{'aleatoric':>14}{'epistemic':>14}{'aleat. share':>14}")
    for prop, r in result["per_property"].items():
        if not r.get("replayed"):
            continue
        v = r["variance_split"]
        add(f"   {prop:<20}{_fmt(v['median_aleatoric'], 14)}"
            f"{_fmt(v['median_epistemic'], 14)}"
            f"{_fmt(v['aleatoric_fraction_of_total'], 14)}")

    if any("logo" in r for r in result["per_property"].values()):
        add("")
        add("4b. THE GATE'S OWN NUMBERS, through the shipped `evaluate`")
        add(f"   {'property':<20}{'logo_r2':>12}{'calib':>12}{'nll':>12}"
            f"{'hold_n':>9}{'groups':>9}")
        for prop, r in result["per_property"].items():
            lg = r.get("logo")
            if not lg:
                continue
            add(f"   {prop:<20}{_fmt(lg['logo_r2'])}{_fmt(lg['calibration'])}"
                f"{_fmt(lg['nll'])}{_fmt(lg['holdout_n'], 9)}"
                f"{_fmt(lg['n_holdout_groups'], 9)}")

    add("")
    add("5. THE SERVED WEIGHTS (ensemble.pt) -- a different fit, and the one that would steer")
    served = result.get("served")
    if not served:
        add("   not asked for: pass --version-dir to read them")
    elif served.get("error"):
        add(f"   UNREADABLE: {served['error']}")
    else:
        add(f"   {'property':<20}{'transform':>12}{'med sd':>12}{'med |res|':>12}"
            f"{'corpus sd':>12}{'pinned':>10}")
        for prop, s in served["per_property"].items():
            if "reason" in s:
                add(f"   {prop:<20}{s['reason']}")
                continue
            add(f"   {prop:<20}{s['variance_transform']:>12}"
                f"{_fmt(s['sigma']['median'])}"
                f"{_fmt(s['abs_residual_in_sample']['median'])}"
                f"{_fmt(s['corpus_sd_of_truth'])}"
                f"{_fmt(s['log_var']['pooled']['fraction_pinned'], 10)}")
    add("")
    add("=" * 78)
    return "\n".join(lines)


# -- entry point -------------------------------------------------------------


def logo_report(rows: List[Dict[str, Any]], job: Dict[str, Any], transform: str,
                fit_rule: Dict[str, Any]) -> Dict[str, Any]:
    """`logo_r2` under a given fit rule, through the SHIPPED `evaluate`.

    Reusing `evaluate` rather than re-deriving the folds is the point: `logo_r2` is the number
    the gate reads, and a probe that computed its own would be measuring a different quantity
    at the moment somebody needed to trust it. The cost is 32 extra fits per property, which
    is what a real round already pays -- v5's whole round was 87.8 s of CPU.
    """
    def fit(train, inner_job):
        return torch_ensemble(train, {**inner_job, "variance_transform": transform, **fit_rule})

    report = evaluate(list(rows), job, fit)
    return {k: report.get(k) for k in
            ("logo_r2", "nll", "calibration", "holdout_n", "n_holdout_groups", "validated")}


def run(job_path: str, version_dir: Optional[str] = None,
        transform: str = "clamp", fit_rule: str = "published",
        with_logo: bool = False) -> Dict[str, Any]:
    """Replay a published round under `transform`, and report where its variance comes from.

    **`transform` defaults to `"clamp"` and not to the trainer's current default**, because the
    probe's first job is to reproduce a published round -- and every round up to v5 was fitted
    under `clamp`. Replaying one under `sigmoid` produces a different model, which the
    reproduction check would correctly refuse. Pass `--variance-transform sigmoid` to measure
    what the fix does instead.
    """
    if transform not in VARIANCE_TRANSFORMS:
        raise ValueError(f"unknown variance transform {transform!r}; "
                         f"known: {list(VARIANCE_TRANSFORMS)}")
    if fit_rule not in FIT_RULES:
        raise ValueError(f"unknown fit rule {fit_rule!r}; known: {list(FIT_RULES)}")
    with open(job_path) as fh:
        job = json.load(fh)

    metrics_path = os.path.join(os.path.dirname(os.path.abspath(job_path)), "metrics.json")
    published: Dict[str, Any] = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as fh:
            published = (json.load(fh) or {}).get("per_property") or {}
    else:
        metrics_path = ""

    properties = [str(p) for p in job.get("properties") or []]
    by_property = {
        prop: [e for e in job["examples"]
               if str(e.get("property_name") or "") == prop]
        for prop in properties
    }

    per_property: Dict[str, Any] = {}
    for prop, rows in by_property.items():
        per_property[prop] = replay_property(rows, job, published.get(prop), transform,
                                             FIT_RULES[fit_rule])
        if with_logo:
            per_property[prop]["logo"] = logo_report(rows, job, transform,
                                                     FIT_RULES[fit_rule])

    gaps = [g for r in per_property.values()
            for g in (r.get("nll_relative_gap"), r.get("calibration_relative_gap"))
            if g is not None]
    if not published:
        reproduction = {"reproduced": False, "worst_relative_gap": None,
                        "verdict": "NO PUBLISHED METRICS BESIDE THIS JOB -- nothing to "
                                   "reproduce against, so this run proves nothing"}
    elif not gaps:
        reproduction = {"reproduced": False, "worst_relative_gap": None,
                        "verdict": "NOTHING REPLAYED -- no property produced a holdout"}
    elif transform != "clamp" or fit_rule != "published":
        # Not a failure: a round refitted under a different rule IS a different model, and the
        # published numbers are the old one's. Saying "not reproduced" here would read as a
        # defect, and saying "reproduced" would be false, so it says which it is.
        reproduction = {
            "reproduced": False, "worst_relative_gap": max(gaps),
            "verdict": (f"NOT COMPARABLE BY DESIGN: this replay used transform {transform!r} "
                        f"and fit rule {fit_rule!r}, while the published numbers were fitted "
                        f"under 'clamp'/'published'. The gaps below are the SIZE OF THE "
                        f"CHANGE, not an error. Worst {max(gaps):.3e}"),
            "interpretable": True,
        }
    else:
        worst = max(gaps)
        ok = worst <= REPRODUCTION_TOLERANCE
        reproduction = {
            "reproduced": ok,
            "worst_relative_gap": worst,
            "interpretable": ok,
            "verdict": (f"REPRODUCED, worst relative gap {worst:.3e}" if ok else
                        f"NOT REPRODUCED, worst relative gap {worst:.3e} exceeds "
                        f"{REPRODUCTION_TOLERANCE:g}"),
        }

    result: Dict[str, Any] = {
        "job_path": os.path.abspath(job_path),
        "metrics_path": metrics_path,
        "bounds": [LOG_VAR_LO, LOG_VAR_HI],
        "variance_transform": transform,
        "fit_rule": fit_rule,
        "reproduction": reproduction,
        "per_property": per_property,
    }
    if version_dir:
        try:
            result["served"] = served_report(version_dir, by_property)
        except Exception as exc:  # noqa: BLE001 -- the probe reports, it does not die
            result["served"] = {"error": f"{type(exc).__name__}: {exc}"}
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Model B's predicted variance, instrumented")
    parser.add_argument("--job", required=True,
                        help="path to a published round's job.json")
    parser.add_argument("--version-dir", default=None,
                        help="registry version directory holding ensemble.pt (optional)")
    parser.add_argument("--variance-transform", default="clamp",
                        choices=list(VARIANCE_TRANSFORMS),
                        help="the rule the REPLAY is fitted under; default 'clamp', which is "
                             "what every round up to v5 used and what the reproduction check "
                             "needs. Served weights always carry their own.")
    parser.add_argument("--fit-rule", default="published", choices=list(FIT_RULES),
                        help="'published' replays the fit v1-v5 used (raw target, no warm-up) "
                             "and is what the reproduction check needs; 'current' replays the "
                             "trainer as it stands.")
    parser.add_argument("--logo", action="store_true",
                        help="also run the full leave-one-group-out evaluation through the "
                             "shipped `evaluate`, which is where `logo_r2` comes from. 32 "
                             "extra fits a property.")
    parser.add_argument("--json", default=None,
                        help="also write the full result as JSON to this path")
    args = parser.parse_args(argv)

    result = run(args.job, args.version_dir, args.variance_transform, args.fit_rule,
                 args.logo)
    print(render(result))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(result, fh, indent=2)
        print(f"wrote {args.json}")
    # **Exit 0 whatever the numbers say.** The reproduction verdict is in the output and in the
    # JSON; a non-zero exit here would make a shell script decide what a measurement means.
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
