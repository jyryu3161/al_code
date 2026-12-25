"""Study readouts for completed on-policy comparisons.

Common-panel validation, finite labelled replays, and prospective acquisitions
answer different questions. This module accepts prospective runs only. It never
reports the unknown recall of the entire supplier catalogue.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from sklearn.decomposition import PCA

from aldock.study.audit import inspect
from aldock.study.checks import ledger
from aldock.study.design import SURROGATES, read_plan
from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.metrics import model_summary, rho
from aldock.study.shortlist import emit
from aldock.study.workflow import Study

POLICIES = ("weighted", "greedy", "ungated")
SCORES = ["row", "pool_index", "CID", "mu", "sigma", "acquisition", "utility", "uncertainty"]
KEYS = ["arm", "seed"]


def q90(values):
    """Lower edge of the highest ceiling(10%) finite observations, including ties."""
    x = np.asarray(values, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Need nonempty finite reference distribution")
    n = (len(x) + 9) // 10
    return float(np.partition(x, -n)[-n])


def ratio(a, b):
    return a / b if b else np.nan


def hac_adjusted(initial, queries, field="CNNaffinity", threshold=None, width=3):
    """Direct standardization to the observed size mix in supported strata."""
    if width < 1 or field not in {"CNNaffinity", "vina_min"}:
        raise ValueError("Invalid stratification parameters")

    def sample(d):
        x = d.loc[d.status.eq("scored"), ["heavy", field]].copy()
        if not len(x) or not np.isfinite(x).all().all() or not x.heavy.gt(0).all():
            raise ValueError("Missing size or score")
        x["lower"] = (x.heavy // width) * width
        return x

    ref, acq = sample(initial), sample(queries)
    if threshold is None:
        threshold = q90(ref[field]) if field == "CNNaffinity" else -9.0
    for x in (ref, acq):
        x["event"] = x[field].ge(threshold) if field == "CNNaffinity" else x[field].le(threshold)

    def grouped(x, tag):
        return (
            x.groupby("lower")
            .event.agg(["size", "sum"])
            .rename(columns={"size": "n_" + tag, "sum": "events_" + tag})
        )

    bins = (
        grouped(ref, "initial")
        .join(grouped(acq, "selected"), how="outer")
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    bins["upper"] = bins.lower + width - 1
    supported = bins.n_initial.gt(0) & bins.n_selected.gt(0)
    bins["supported"] = supported
    total = int(bins.loc[supported, "n_selected"].sum())
    bins["weight"] = bins.n_selected.where(supported, 0) / total if total else 0.0
    bins["ref_rate"] = bins.events_initial / bins.n_initial.where(bins.n_initial > 0)
    bins["selected_rate"] = bins.events_selected / bins.n_selected.where(bins.n_selected > 0)
    expected = float((bins.weight * bins.ref_rate).sum()) if total else np.nan
    adjusted = float((bins.weight * bins.selected_rate).sum()) if total else np.nan
    result = dict(
        endpoint=field,
        threshold=threshold,
        requested=len(queries),
        initial_scored=len(ref),
        selected_scored=len(acq),
        initial_rate=ref.event.mean(),
        selected_rate=acq.event.mean(),
        heavy_rho=rho(ref.heavy, ref[field]),
        mean_initial=ref.heavy.mean(),
        mean_selected=acq.heavy.mean(),
        crude_enrichment=ratio(acq.event.mean(), ref.event.mean()),
        n_supported=total,
        coverage=total / len(acq),
        expected=expected,
        selected_in_support=adjusted,
        enrichment=ratio(adjusted, expected),
    )
    bins["endpoint"] = field
    return result, bins


def label_rows(d):
    d = d.copy()
    d["scored"] = d.status.eq("scored")
    if not np.isfinite(d.loc[d.scored, ["CNNaffinity", "vina_min"]]).all().all():
        raise ValueError("Scored observation has no finite measurements")
    if d.loc[d.scored, "passes"].isna().any():
        raise ValueError("Missing template result")
    d["passed"] = d.scored & d.passes.eq(True)
    return d


def attach_forecasts(root, obs, plan):
    """Reattach the pre-docking predictions without training on the queried results."""
    rows = []
    for cycle in range(1, plan.cycles + 1):
        work = root / f"selection_{cycle:02d}"
        record = json.loads((work / "record.json").read_text())
        selected = pd.read_parquet(work / "top.parquet", columns=SCORES)
        before = pd.read_parquet(work / "predictions.parquet", columns=["sigma"])
        if (
            len(selected) != plan.batch * 2
            or len(before) != record["pool"]
            or record["n_attempted_previously"] != len(obs[obs.cycle < cycle])
        ):
            raise ValueError("Inconsistent query or population size")
        selected["cycle"] = cycle
        selected["order"] = np.arange(1, len(selected) + 1)
        selected["alpha"] = record["alpha"]
        selected["pool_spread"] = before.sigma.mean()
        selected["available"] = len(before)
        selected["training"] = record["n_training"]
        rows.append(selected)
    forecasts = pd.concat(rows, ignore_index=True)
    out = obs[obs.cycle > 0].merge(
        forecasts, on=["CID", "row", "cycle", "pool_index"], how="left", validate="one_to_one"
    )
    if (
        len(out) != len(forecasts)
        or not np.isfinite(out[["mu", "sigma", "acquisition"]]).all().all()
    ):
        raise ValueError("Prediction and docking identifiers disagree")
    return out.sort_values(["cycle", "order"]).reset_index(drop=True)


def curves(initial, queries, censored=True):
    initial, queries = map(label_rows, [initial, queries])
    fixed = q90(initial.loc[initial.scored, "CNNaffinity"])
    own = q90(queries.loc[queries.scored, "CNNaffinity"])
    d = queries.copy()
    d["high"] = d.scored & d.CNNaffinity.ge(fixed)
    d["valid_high"] = d.high & d.passed
    d["own_high"] = d.scored & d.CNNaffinity.ge(own)
    d["operational"] = d.passed if censored else d.scored
    own_total = int(d.own_high.sum())
    rows = []
    for k, g in d.groupby("cycle", sort=True):
        if not (
            g.available.nunique()
            == g.training.nunique()
            == g.alpha.nunique()
            == g.pool_spread.nunique()
            == 1
        ):
            raise ValueError("Cycle covariates must be constant")
        seen = d[d.cycle <= k]
        rows.append(
            dict(
                cycle=k,
                alpha=g.alpha.iloc[0],
                training=int(g.training.iloc[0]),
                n_available=int(g.available.iloc[0]),
                n_requested=len(g),
                n_scored=g.scored.sum(),
                n_missing=(~g.scored).sum(),
                n_passed=g.passed.sum(),
                n_added=g.in_training.sum(),
                pool_spread=g.pool_spread.iloc[0],
                selected_sd=g.sigma.mean(),
                selected_score=g.CNNaffinity.mean(),
                n_high=g.high.sum(),
                high_total=seen.high.sum(),
                valid_high_total=seen.valid_high.sum(),
                high_threshold=fixed,
                high_rate_per_request=seen.high.sum() / len(seen),
                own_threshold=own,
                own_total=own_total,
                own_cumulative=seen.own_high.sum() / own_total,
                heavy=g.heavy.mean(),
                n_positive_vina=g.vina_min.gt(0.0).sum(),
            )
        )
    return d, pd.DataFrame(rows)


def threshold_curves(queries, step=0.5):
    """Apply identical post-hoc eligibility to both arms and expose policy-dependent retention."""
    if step <= 0:
        raise ValueError("Positive bin width required")
    scored = queries.loc[queries.scored]
    bins = (
        np.arange(
            np.floor(scored.CNNaffinity.min() / step), np.floor(scored.CNNaffinity.max() / step) + 1
        )
        * step
    )
    data = []
    for (arm, seed), arm_d in scored.groupby(KEYS):
        for lower in bins:
            above = arm_d.loc[arm_d.CNNaffinity.ge(lower)]
            segment = above.loc[above.CNNaffinity.lt(lower + step)]
            n = len(segment)
            data.append(
                dict(
                    arm=arm,
                    seed=seed,
                    lower=lower,
                    upper=lower + step,
                    n=n,
                    failed=int((~segment.passed).sum()),
                    rejection=ratio((~segment.passed).sum(), n),
                    rejection_all=float((~arm_d.passed).mean()),
                    all_above=len(above),
                    passed_above=above.passed.sum(),
                    operational_above=above.operational.sum(),
                )
            )
    return pd.DataFrame(data)


def prediction_metrics(q, initial):
    """All scored queries enter. High positive Vina energies remain visible."""
    valid = q.loc[q.status.eq("scored")].rename(
        columns={"CNNaffinity": "y", "mu": "predicted", "sigma": "spread"}
    )
    scores = model_summary(valid)
    ref = initial.loc[initial.status.eq("scored"), "CNNaffinity"]
    threshold = q90(ref)
    best = valid.sort_values(["predicted", "CID"], ascending=[False, True]).head(scores["k"])
    scores.update(
        requested=len(q),
        missing=len(q) - len(valid),
        n_failed_gate=(~valid.passes.eq(True)).sum(),
        positive_vina=valid.vina_min.gt(0.0).sum(),
        reference_threshold=threshold,
        fraction_top5=best.y.ge(threshold).mean(),
        fraction_all=valid.y.ge(threshold).mean(),
        energy7_top5=best.vina_min.le(-7.0).mean(),
        energy7_all=valid.vina_min.le(-7.0).mean(),
    )
    return scores


def runtime(root, plan):
    fields = ["fit_and_predict_s", "select_and_verify_s"]
    output = []
    for k in range(1, plan.cycles + 1):
        timing = json.loads((root / f"selection_{k:02d}/timing.json").read_text())
        extra = root / f"scores_{k:02d}/elapsed.json"
        ondisk = json.loads(extra.read_text()) if extra.exists() else {}
        simultaneous = len(ondisk.get("simultaneous_runs", []))
        full = simultaneous == 1 and not ondisk.get("resumed", True) and not timing["resumed"]
        output.append(
            dict(
                cycle=k,
                **{x: timing[x] for x in fields},
                selection_resumed=timing["resumed"],
                simultaneous_runs=simultaneous,
                full_eligible=full,
                elapsed_s=ondisk["elapsed_s"] if full else np.nan,
                shared_wall_s=ondisk.get("elapsed_s"),
                workers=ondisk.get("workers"),
                docking_s=ondisk["docking_s"] if full else np.nan,
                rescoring_s=ondisk["rescoring_s"] if full else np.nan,
            )
        )
    return pd.DataFrame(output)


def trajectory(d, seed):
    """One PCA for both acquisition arms without double-counting shared structures."""
    d = d.loc[d.arm.isin(["weighted", "greedy"]) & d.seed.eq(seed)].copy()
    if set(d.arm) != {"weighted", "greedy"}:
        raise ValueError("A matched pair of policies is required")
    shared = d[["key", "SMILES"]].drop_duplicates().sort_values("key")
    if not shared.key.is_unique:
        raise ValueError("A connectivity has conflicting structures")
    fp = GetMorganGenerator(radius=2, fpSize=1024)
    x = np.stack([fp.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in shared.SMILES])
    model = PCA(n_components=2, svd_solver="covariance_eigh").fit(x)
    for v in model.components_:
        if v[np.argmax(np.abs(v))] < 0:
            v *= -1
    z = model.transform(x)
    mapped = shared[["key"]].copy()
    mapped[["PC1", "PC2"]] = z
    loc = d[["arm", "seed", "CID", "key", "cycle"]].merge(mapped, on="key", validate="many_to_one")
    ratios = model.explained_variance_ratio_
    info = [
        dict(
            arm=a,
            seed=seed,
            n_unique_fit=len(shared),
            n=len(g),
            cycle_rho_pc1=rho(g.cycle, g.PC1),
            cycle_rho_pc2=rho(g.cycle, g.PC2),
            var_pc1=ratios[0],
            var_pc2=ratios[1],
        )
        for a, g in loc.groupby("arm")
    ]
    return loc, pd.DataFrame(info)


def compare(config, output, *, models=False):
    runner = Study(config)
    required = set(SURROGATES) if models else set(POLICIES)
    raw = {}
    input_hashes = {}
    for name, (plan, _, _, panel, _) in runner.inputs.items():
        if (
            panel is not None
            or models != hasattr(plan, "surrogate")
            or plan.cycles != 15
            or (plan.initial, plan.batch) != ((1024, 512) if models else (4096, 2048))
        ):
            raise ValueError(f"Wrong prospective comparison plan for {name}")
        arm = plan.surrogate if models else (plan.policy if plan.template else "ungated")
        design = (plan.policy, plan.template)
        if design != ("greedy" if arm == "greedy" else "weighted", arm != "ungated"):
            raise ValueError("Conflicting policy settings")
        if (arm, plan.seed) in raw:
            raise ValueError("Duplicate comparison")
        raw[arm, plan.seed] = name
        if not (runner.runs / name / f"scores_{plan.cycles:02d}/audit.json").is_file():
            raise ValueError(f"Incomplete study {name}")
    seeds = sorted({x[1] for x in raw})
    if len(seeds) != 3 or set(raw) != {(arm, seed) for arm in required for seed in seeds}:
        raise ValueError("Incomplete set of matched runs")
    tables = {}

    def add(tag, data, arm, seed):
        tables.setdefault(tag, []).append(data.assign(arm=arm, seed=seed))

    for seed in seeds:
        same = None
        for arm in sorted(required):
            name = raw[arm, seed]
            root = runner.runs / name
            if not inspect(runner, name)["finished"]:
                raise ValueError("Open docking ledger")
            plan = read_plan(root)
            obs = ledger(root, plan.cycles)
            initial = obs.loc[obs.cycle == 0]
            if not initial.origin.eq("screen").all():
                raise ValueError("Random initialization required")
            common = initial[
                ["CID", "key", "SMILES", "status", "CNNaffinity", "vina_min", "passes", "pose"]
            ]
            if same is None:
                same = common
            else:
                pd.testing.assert_frame_equal(same, common, check_exact=True)
            input_hashes[name] = dict(
                design=file_hash(root / "design.json"),
                requests=[
                    file_hash(root / f"queue_{k:02d}.parquet") for k in range(plan.cycles + 1)
                ],
                labels=[
                    file_hash(root / f"scores_{k:02d}/audit.json") for k in range(plan.cycles + 1)
                ],
                models=[
                    file_hash(root / f"selection_{k:02d}/record.json")
                    for k in range(1, plan.cycles + 1)
                ],
            )
            query = attach_forecasts(root, obs, plan)
            picks, stats = curves(initial, query, plan.template)
            times = runtime(root, plan)
            add("curves", stats, arm, seed)
            add("timing", times, arm, seed)
            fields = [
                *SCORES,
                "SMILES",
                "key",
                "heavy",
                "cycle",
                "order",
                "CNNaffinity",
                "vina_min",
                "pose",
                "status",
                "scored",
                "passed",
                "operational",
                "high",
                "valid_high",
                "own_high",
                "in_training",
            ]
            add("picks", picks[fields], arm, seed)
            if models:
                summary = prediction_metrics(query, initial)
                for field in [
                    "fit_and_predict_s",
                    "select_and_verify_s",
                    "elapsed_s",
                    "docking_s",
                    "rescoring_s",
                ]:
                    summary[field] = times[field].sum(min_count=plan.cycles)
                summary["resumed"] = times.selection_resumed.any()
                add("model_runs", pd.DataFrame([summary]), arm, seed)
            else:
                for endpoint in ["CNNaffinity", "vina_min"]:
                    values, details = hac_adjusted(initial, query[query.cycle <= 3], endpoint)
                    add("size_adjustment", pd.DataFrame([values]), arm, seed)
                    add("size_bins", details, arm, seed)
    result = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    if models:
        ordered = result["model_runs"].sort_values(["arm", "rho", "seed"])
        if not np.isfinite(ordered.rho).all():
            raise ValueError("Cannot order runs by rank correlation")
        result["median_seeds"] = (
            ordered.groupby("arm", as_index=False).nth(1).reset_index(drop=True)
        )
    else:
        result["thresholds"] = threshold_curves(result["picks"])
        result["pca"], result["pca_summary"] = trajectory(result["picks"], seeds[0])
    output.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for key, df in result.items():
        file = output / f"{key}.csv"
        emit(file, df.to_csv(index=False).encode())
        hashes[key] = file_hash(file)
    lock_design(
        output / "provenance.json",
        dict(
            config=file_hash(config),
            sources=input_hashes,
            artifacts=hashes,
            kind="models" if models else "ablation",
            seeds=seeds,
        ),
    )
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models", action="store_true")
    a = p.parse_args(argv)
    result = compare(a.config, a.output, models=a.models)
    print({k: len(v) for k, v in result.items()})


if __name__ == "__main__":
    main()
