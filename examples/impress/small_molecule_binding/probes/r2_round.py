"""R2's read-out: a real round over the two surviving properties, published and served.

**Criteria G1, G4 and G7.** It runs `run_round` -- the shipped one, not a reimplementation --
over the corpus a published job carries, then loads the version back through `preorg_predictor`
and reports what a client would actually receive. The point is that every number here comes
from the path a campaign uses, because the failure this episode risks is a contract that looks
right in three files and disagrees at the one place they meet.

It also reports the gate's own `logo_r2` per property, so G7 can say whether removing a
property changed the two that remain. It should not: they are separate regressions sharing a
corpus, and if their numbers move, something coupled them that nobody meant to.

Exits 0 whatever the numbers say. The criteria are read from the output, never from an exit
code -- `scan_sensitive.py` taught this project that lesson the other way round.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROME_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
if _ROME_ROOT not in sys.path:
    sys.path.insert(0, _ROME_ROOT)

from examples.impress.small_molecule_binding.preorg import (  # noqa: E402
    DEFAULT_PROPERTIES,
    DERIVED_PROPERTY,
)
from examples.impress.small_molecule_binding.preorg_train_wrapper import (  # noqa: E402
    RISK_BASIS_METRIC,
    SERVED_PROPERTIES,
    preorg_predictor,
    run_round,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="a published round's job.json")
    parser.add_argument("--out", required=True, help="where to write this round")
    args = parser.parse_args(argv)

    # **WHICH asteer answered.** Printed, not assumed: this probe once reported `model_unknown`
    # for both properties because the job ran it under `python -I`, and `-I` implies `-E`, so
    # PYTHONPATH was ignored and the MAIN checkout's `asteer` was imported -- the one without
    # the per-property table. The numbers looked like a gate verdict and were an import.
    import asteer  # noqa: PLC0415
    from asteer.promotion import PROPERTIES_FOR_MODEL  # noqa: PLC0415
    print(f"asteer from   : {asteer.__file__}")
    print(f"gate knows    : {sorted(PROPERTIES_FOR_MODEL)}")

    with open(args.job) as fh:
        job = json.load(fh)

    print("=" * 78)
    print("R2: a round over the properties Model B still trains on")
    print(f"  DEFAULT_PROPERTIES : {list(DEFAULT_PROPERTIES)}")
    print(f"  SERVED_PROPERTIES  : {list(SERVED_PROPERTIES)}")
    print(f"  corpus             : {len(job['examples'])} rows from {args.job}")
    by_prop: Dict[str, int] = {}
    for e in job["examples"]:
        by_prop[str(e.get("property_name") or "")] = by_prop.get(
            str(e.get("property_name") or ""), 0) + 1
    print(f"  rows by property   : {by_prop}")
    # **G2 at the point it matters.** The corpus the round reads still carries the dropped
    # property; what changes is that the round does not name it.
    print(f"  rotamer_entropy rows still present: {by_prop.get('rotamer_entropy', 0)}")

    job = {**job,
           "properties": list(DEFAULT_PROPERTIES),
           "output_dir": os.path.join(args.out, "round"),
           "registry_root": os.path.join(args.out, "registry")}
    os.makedirs(job["output_dir"], exist_ok=True)

    print()
    print("--- running the shipped run_round")
    out_dir = run_round(job)
    with open(os.path.join(out_dir, "metrics.json")) as fh:
        metrics = json.load(fh)

    print()
    print("G7: the gate's own numbers, per property")
    print(f"  {'property':<20}{'logo_r2':>12}{'calib':>12}{'nll':>12}{'hold_n':>9}")
    for prop, r in (metrics.get("per_property") or {}).items():
        print(f"  {prop:<20}{r['logo_r2']:12.4f}{r['calibration']:12.4f}"
              f"{r['nll']:12.4f}{r['holdout_n']:9d}")

    # **A-1 (asteer backlog 212): what this round published, and what it did NOT.**
    #
    # This block used to read the MERGED version -- `registry/<model_id>/v<N>` -- and print its
    # headline as *"worst of the above"*. That version no longer exists: R2b commit 1 kept
    # publishing it for one commit while serving moved, commit 2 moved serving, and the
    # publication outlived both until this episode retired it. So the probe now reports the
    # registry as it finds it, and names the two ids that must NOT be there.
    print()
    print("A-1: every id this round published")
    registry_root = job["registry_root"]
    published = sorted(d for d in os.listdir(registry_root)
                       if os.path.isdir(os.path.join(registry_root, d)))
    for model_id in published:
        model_dir = os.path.join(registry_root, model_id)
        versions = sorted(int(d[1:]) for d in os.listdir(model_dir)
                          if d.startswith("v") and d[1:].isdigit())
        print(f"  {model_id:<34} v{versions[-1] if versions else '-'}")
    retired = [str(job["model_id"]), f"{job['model_id']}.rotamer_entropy"]
    present = [m for m in retired if m in published]
    print(f"  retired ids that must be absent: {retired}")
    print(f"  PRESENT (must be empty): {present or 'none'}")
    print(f"  expected exactly {len(SERVED_PROPERTIES)} ids, got {len(published)}")

    # R2b: the per-property versions, and the gate's verdict on each ALONE.
    print()
    print("R2b H1/H2: one version per property, judged on its own evidence")
    from asteer.promotion import decide  # noqa: PLC0415

    per_property = {}
    for prop in SERVED_PROPERTIES:
        prop_id = f"{job['model_id']}.{prop}"
        versions = sorted(int(d[1:]) for d in os.listdir(
            os.path.join(job["registry_root"], prop_id))
            if d.startswith("v") and d[1:].isdigit())
        with open(os.path.join(job["registry_root"], prop_id, f"v{versions[-1]}",
                               "manifest.json")) as fh:
            pm = json.load(fh)
        from asteer.contracts import ModelManifest, from_mapping  # noqa: PLC0415
        d = decide(from_mapping(ModelManifest, pm))
        per_property[prop_id] = {"version": versions[-1], "trained_on": pm.get("trained_on"),
                                 "logo_r2": pm.get("logo_r2"),
                                 "calibration": pm.get("calibration"),
                                 "outcome": d.outcome.name, "rule": d.rule}
        print(f"  {prop_id:32} v{versions[-1]}  trained_on={pm.get('trained_on')!r:16}"
              f" logo_r2={pm.get('logo_r2'):8.4f}  {d.outcome.name:10} {d.rule or ''}")

    # R2b commit 2 (H4): the merge, done exactly as `PreorgScoreAgent` does it, and the
    # proof that moving the risk did not change it.
    print()
    print("R2b H4: serving per property, and merging")
    from asteer.risk import RISK_KEY_PREFIX, combine_risk  # noqa: PLC0415

    z, z_sigma, merged, attribution = {}, {}, {}, {}
    for prop in SERVED_PROPERTIES:
        prop_id = f"{job['model_id']}.{prop}"
        vn = per_property[prop_id]["version"]
        vdir = os.path.join(job["registry_root"], prop_id, f"v{vn}")
        pv, ps = preorg_predictor(vdir)({"embedding": job["examples"][0]["x"]})
        for key in pv:
            if key.startswith(RISK_KEY_PREFIX):
                z[key[len(RISK_KEY_PREFIX):]] = pv[key]
                if key in ps:
                    z_sigma[key[len(RISK_KEY_PREFIX):]] = ps[key]
            else:
                merged[key] = pv[key]
                attribution[key] = f"{prop_id}@v{vn}"
        print(f"  {prop_id:32} serves {sorted(pv)}")
    risk, risk_sigma = combine_risk(z, z_sigma)
    print(f"  merged metrics            : {sorted(merged)}")
    print(f"  attribution               : {attribution}")
    print(f"  risk at the merge         : {risk:.6f}  sd {risk_sigma:.6f}")
    # **The one-bundle comparison cannot be made from a round any more, and that is the point
    # of this episode rather than a gap in this probe.** R2b H4 compared the risk computed at
    # the merge against the same risk from the MERGED bundle, and job `25380721` recorded them
    # `identical: True` -- 0.359450 against 0.35944968477427364. The merged bundle is retired
    # here, so there is no second computation left to disagree. The recorded result stands as
    # the evidence; a probe that re-derived it would have to publish the retired version to do
    # so, which is exactly what must stop.
    print("  risk from the ONE bundle  : not available -- the merged bundle is retired "
          "(recorded identical to 1e-9 by job 25380721)")

    # **What the merge ASSEMBLES, against what the client is finally handed.** These are two
    # different sets and the first version of this check conflated them: `merged` holds the
    # per-property metrics the versions served, while `induced_fit_risk` and its basis count
    # are COMPUTED at the merge by `combine_risk` -- the two lines above -- and added after.
    # Comparing `merged` against the full served key set therefore reported the risk keys as
    # MISSING on a run where the risk was computed correctly and printed two lines earlier.
    served = {**merged, DERIVED_PROPERTY: risk,
              RISK_BASIS_METRIC: float(len(SERVED_PROPERTIES))}
    expected_keys = {*SERVED_PROPERTIES, DERIVED_PROPERTY, RISK_BASIS_METRIC}
    missing = sorted(expected_keys - set(served))
    extra = sorted(set(served) - expected_keys)
    print(f"  assembled from versions   : {sorted(merged)}")
    print(f"  computed at the merge     : {[DERIVED_PROPERTY, RISK_BASIS_METRIC]}")
    print(f"  expected keys for a client: {sorted(expected_keys)}")
    print(f"  MISSING: {missing or 'none'}    UNEXPECTED: {extra or 'none'}")

    with open(os.path.join(args.out, "r2_round.json"), "w") as fh:
        json.dump({"metrics": metrics,
                   "published_ids": published, "retired_present": present,
                   "missing": missing, "unexpected": extra,
                   "per_property_versions": per_property,
                   "merge": {"metrics": merged, "served": served, "attribution": attribution,
                             "risk": risk, "risk_sigma": risk_sigma},
                   "rows_by_property": by_prop}, fh, indent=2)
    print()
    print(f"wrote {os.path.join(args.out, 'r2_round.json')}")
    print("=" * 78)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
