"""Rebuild summary CSVs and verify the archived primary screens. No external services."""

import argparse
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ("STK33", "MAP2K4")
PACKAGE = Path(__file__).resolve().parents[1]


def read(path):
    return pd.read_csv(path, low_memory=False, float_precision="round_trip")


def check(test, what):
    if not test:
        raise ValueError(what)


def close(x, y, what):
    check(np.allclose(x, y, atol=2e-9, rtol=1e-10, equal_nan=True), what)


def eq(x, y, what):
    check(np.array_equal(x, y), what)


def hashfile(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def scores(v):
    chosen = v[v.status.eq("scored")]
    with_high = chosen.high.eq(True)
    with_pose = chosen.passes.eq(True)
    matched = int((with_high & with_pose).sum())
    return dict(
        requested=len(v),
        scored=len(chosen),
        failed=len(v) - len(chosen),
        poses=int(chosen.n_modes.sum()),
        passed=int(with_pose.sum()),
        high=int(with_high.sum()),
        joint=matched,
        high_pct=100 * with_high.sum() / len(v),
        joint_pct=100 * matched / len(v),
        median_CNNaffinity=chosen.CNNaffinity.median(),
        median_heavy=chosen.heavy.median(),
    )


def accuracy(v):
    u = v[v.status.eq("scored")]
    err = u.mu - u.CNNaffinity
    return dict(
        mean_spread=v.sigma.mean(),
        mae=err.abs().mean(),
        rmse=np.sqrt((err**2).mean()),
        bias=err.mean(),
        rho=u.mu.rank().corr(u.CNNaffinity.rank()),
        rho_spread_error=u.sigma.rank().corr(err.abs().rank()),
    )


def verify_poses(r, p):
    keys = ["cycle", "request"]
    check(not p.duplicated(keys + ["pose"]).any(), "duplicate pose index")
    check(not r.duplicated(keys).any() and r.CID.is_unique, "duplicate request")
    check(p.selected.isin([True, False]).all(), "missing pose selection")
    counts = p.groupby(keys, sort=True).size()
    ok = r[r.status.eq("scored")].sort_values(keys)
    eq(counts.index.to_numpy(), ok.set_index(keys).index.to_numpy(), "pose IDs")
    eq(counts.to_numpy(), ok.n_modes.to_numpy(), "pose counts")
    check(r.loc[~r.status.eq("scored"), "CNNaffinity"].isna().all(), "failed scores")
    a = p.sort_values(keys + ["CNNaffinity", "pose"], ascending=[True, True, False, True])
    v = a.drop_duplicates(keys, keep="first")
    check(
        v.selected.all() and p.selected.sum() == len(ok),
        "maximum CNNaffinity or tiebreak",
    )
    for f in ["CID", "index", "pose"]:
        eq(ok[f].to_numpy(), v[f].to_numpy(), f)
    for f in ["CNNaffinity", "CNNscore", "vina_energy"]:
        close(ok[f].to_numpy(), v[f].to_numpy(), f)
    close(
        ok.vina_min.to_numpy(),
        p.groupby(keys).vina_energy.min().to_numpy(),
        "minimum Vina energy",
    )
    check(
        (p.groupby(keys).pose.max().to_numpy() == ok.n_modes.to_numpy()).all(),
        "last mode",
    )
    check(p.pose.between(1, 3).all(), "mode index")
    eq(
        ok.passes.to_numpy(),
        ((ok.fitted_rmsd <= 2) & (ok.direction_jaccard >= 0.30)).to_numpy(),
        "template",
    )
    eq(
        ok.fixed_passes.to_numpy(),
        ((ok.fixed_rmsd <= 2) & (ok.direction_jaccard >= 0.30)).to_numpy(),
        "fixed frame",
    )
    eq(
        ok.high_pass.to_numpy(),
        (ok.passes.eq(True) & ok.high.eq(True)).to_numpy(),
        "joint flag",
    )
    eq(ok.high.to_numpy(), (ok.CNNaffinity >= ok.cutoff).to_numpy(), "high flag")
    # No selected batch in these two runs reached the 2,048-example cap.
    eq(ok.passes.to_numpy(), ok.in_training.to_numpy(), "training additions")


def validate_selection(t, r, acq):
    members = ["member_" + str(i) for i in range(5)]
    for k in range(1, 16):
        row = acq.loc[(t, k)]
        s = r[r.cycle.eq(k)]
        check(len(s) == 4096, "batch size")
        close(s[members].mean(axis=1), s.mu, "ensemble mean")
        close(s[members].std(axis=1, ddof=0), s.sigma, "ensemble SD")
        close(s.alpha, 0.8 - (k - 1) * 0.6 / 19, "weight")
        close(s.alpha, row.alpha, "recorded alpha")
        close(s.utility, (s.mu - row.mu_min) / (row.mu_max - row.mu_min), "utility")
        close(
            s.uncertainty,
            (s.sigma - row.sigma_min) / (row.sigma_max - row.sigma_min),
            "uncertainty",
        )
        close(
            s.acquisition,
            s.utility * (1 - row.alpha) + s.uncertainty * row.alpha,
            "acquisition",
        )
        close(s.acquisition.min(), row.acquisition_min, "cutoff")
        check(
            (r.in_training & (r.cycle < k)).sum() == row.training_before,
            "training size",
        )


def project(z):
    """Principal components of the archived 50-dimensional embedding, for display only."""
    z = z - z.mean(axis=0)
    e, V = np.linalg.eigh(z.T @ z)
    v = V[:, ::-1][:, :2].copy()
    for j in range(2):
        v[:, j] *= np.sign(v[np.abs(v[:, j]).argmax(), j])
    return z @ v, 100 * e[::-1][:2] / e.sum()


def rebuild(base):
    data = base / "03_data"
    raw = data / "records"
    cand = base / "04_candidates"
    frozen = json.loads((cand / "frozen_order.json").read_text())
    check(hashfile(cand / "assay_candidates.csv") == frozen["sha256"], "candidate lock")
    a = read(cand / "assay_candidates.csv")
    check(
        len(a) == 60 and a.assay_id.is_unique and a.CID.nunique() == 59,
        "assignment counts",
    )
    check(
        a.loc[a.CID.duplicated(keep=False), "selection_rank"].tolist() == [20, 12],
        "shared compound",
    )
    check((a.target.value_counts() == 30).all(), "target sizes")
    form = read(cand / "forms/screen_form.csv")
    eq(
        a[["target", "assay_id", "CID"]].values,
        form[["target", "assay_id", "CID"]].values,
        "assay order",
    )
    check(form.order_sha256.eq(frozen["sha256"]).all(), "assay linkage")
    check(
        form.percent_control.isna().all()
        and len(read(cand / "forms/kd_form.csv"))
        == len(read(cand / "forms/response_form.csv"))
        == 0,
        "measurement state",
    )
    members = read(data / "cluster_members.csv")
    ranks = read(data / "ranks.csv")
    sim = read(data / "pairwise_similarity.csv")
    emb = read(data / "embedding.csv")
    acq = read(raw / "acquisition.csv").set_index(["target", "cycle"])
    audit = read(raw / "round_checks.csv").set_index(["target", "cycle"])
    pop = read(data / "population.csv").set_index("target")
    allrounds = []
    overview = []
    phase = []
    projection = []
    pairs = []
    fails = []
    yieldrows = []
    sizebins = []
    for t in TARGETS:
        r = read(raw / f"{t}_requests.csv.gz")
        p = read(raw / f"{t}_poses.csv.gz")
        check(r.target.eq(t).all() and p.target.eq(t).all(), "target mismatch")
        eq(r.cycle.to_numpy(), np.repeat(np.arange(16), 4096), "cycle sizes")
        eq(r.request.to_numpy(), np.tile(np.arange(1, 4097), 16), "request order")
        verify_poses(r, p)
        validate_selection(t, r, acq)
        u = r[r.origin.eq("screen")]
        v = r[r.cycle.gt(0)]
        initial = r[r.cycle.eq(0)]
        for name, column in [
            ("screen", "uniform"),
            ("panel_overlap", "matching_library"),
            ("reference_panel", "panel_only"),
        ]:
            check(initial.origin.eq(name).sum() == pop.loc[t, column], f"{t} {name} count")
        check(v.origin.eq("active").all() and len(u) == pop.loc[t, "uniform"], "origins")
        threshold = u.CNNaffinity.dropna().nlargest(math.ceil(u.CNNaffinity.count() / 10)).min()
        close(r.cutoff, threshold, "top decile")
        total = scores(r)
        random = scores(u)
        active = scores(v)
        counter = 0
        for k, g in r.groupby("cycle", sort=True):
            m = scores(g)
            row = audit.loc[(t, k)]
            for f, af in [
                ("scored", "scored"),
                ("requested", "requested"),
                ("passed", "passes"),
                ("poses", "modes"),
            ]:
                check(m[f] == row[af], f"{t} {k} {f}")
            check(g.in_training.sum() == row.added, "training")
            if k:
                counter += m["joint"]
                m.update(accuracy(g))
                m.update(
                    alpha=acq.loc[(t, k), "alpha"],
                    cum_joint=counter,
                    cum_joint_pct=100 * counter / (4096 * k),
                )
            allrounds.append(dict(target=t, cycle=k, **m))
        phases = [
            ("initial_random", u),
            ("rounds_01_15", v),
            ("rounds_01_05", v[v.cycle <= 5]),
            ("rounds_06_10", v[v.cycle.between(6, 10)]),
            ("rounds_11_15", v[v.cycle >= 11]),
            ("rounds_13_15", v[v.cycle >= 13]),
        ]
        for name, g in phases:
            phase.append(dict(target=t, phase=name, **scores(g)))
        # Descriptive standardisation of high scores over the scored subset only.
        for name, g in phases[1:]:
            groups = []
            for subset, prefix in [(u, "random"), (g, "acquired")]:
                piece = subset[subset.status.eq("scored")].copy()
                piece["lower"] = (piece.heavy // 3) * 3
                piece["event"] = piece.high.eq(True).astype(int)
                groups.append(
                    piece.groupby("lower").event.agg(["size", "sum"]).add_prefix(prefix + "_")
                )
            strata = pd.concat(groups, axis=1).sort_index().fillna(0).astype(int).reset_index()
            strata["upper"] = strata.lower + 2
            strata["supported"] = (strata.random_size > 0) & (strata.acquired_size > 0)
            strata["expected_high"] = (
                strata.random_sum * strata.acquired_size / strata.random_size
            ).where(strata.supported)
            strata.insert(0, "phase", name)
            strata.insert(0, "target", t)
            sizebins.append(strata)
        for (k, why), g in r[~r.status.eq("scored")].groupby(["cycle", "detail"], dropna=False):
            fails.append(dict(target=t, cycle=k, reason=why, failed=len(g)))
        rt = (
            ranks[ranks.target.eq(t)]
            .copy()
            .sort_values(["CNNaffinity", "CID"], ascending=[False, True])
        )
        valid = r[r.passes.eq(True) & (r.origin != "reference_panel")].sort_values(
            ["CNNaffinity", "CID"], ascending=[False, True]
        )
        eq(rt.CID.to_numpy(), valid.CID.to_numpy(), "rank list")
        for field in rt.columns.difference(["target", "CID", "nomination_rank"]):
            close(rt[field].to_numpy(), valid[field].to_numpy(), f"{t} ranked {field}")
        eq(
            rt.nomination_rank.to_numpy(),
            (-rt.CNNaffinity).rank(method="min").to_numpy(),
            "min rank",
        )
        c = members[members.target.eq(t)].copy()
        z = emb[emb.target.eq(t)]
        eq(
            c.CID.to_numpy(),
            rt[rt.nomination_rank <= 1000].CID.to_numpy(),
            "cluster pool",
        )
        eq(c.CID.to_numpy(), z.CID.to_numpy(), "embedding order")
        for field in ["cycle", "nomination_rank", "CNNaffinity"]:
            close(
                c[field].to_numpy(),
                rt[field].head(len(c)).to_numpy(),
                f"{t} clustering {field}",
            )
        eq(
            c.cluster_size.to_numpy(),
            c.groupby("cluster").CID.transform("size").to_numpy(),
            "cluster sizes",
        )
        assignment = a[a.target.eq(t)]
        best = c.drop_duplicates("cluster")
        eq(assignment.CID.to_numpy(), best.CID.to_numpy(), "cluster winners")
        eq(assignment.cluster.to_numpy(), best.cluster.to_numpy(), "labels")
        eq(assignment.selection_rank.to_numpy(), np.arange(1, 31), "assignment order")
        for f in [
            "CNNaffinity",
            "cycle",
            "pose",
            "vina_energy",
            "vina_min",
            "nomination_rank",
        ]:
            close(
                assignment[f].to_numpy(),
                rt.set_index("CID").loc[assignment.CID, f].to_numpy(),
                f + " of candidates",
            )
        xy, e = project(z.filter(regex="^umap_").to_numpy())
        xydata = c[["target", "CID", "cycle", "nomination_rank", "cluster", "cluster_size"]].copy()
        xydata["PC1"] = xy[:, 0]
        xydata["PC2"] = xy[:, 1]
        xydata["var1_pct"] = e[0]
        xydata["var2_pct"] = e[1]
        xydata["representative"] = c.CID.isin(assignment.CID)
        xydata["top30"] = c.CID.isin(rt.head(30).CID)
        projection.append(xydata)
        for label, ids in [
            ("unclustered", rt.head(30).CID),
            ("representatives", assignment.CID),
        ]:
            s = sim[(sim.target == t) & (sim.method == label)]
            check(
                len(s) == 435
                and set(zip(s["first"], s["second"], strict=True)) == set(combinations(ids, 2)),
                "pair set",
            )
            pairs.append(
                dict(
                    target=t,
                    group=label,
                    n=len(s),
                    median=s.tanimoto.median(),
                    p95=s.tanimoto.quantile(0.95),
                    maximum=s.tanimoto.max(),
                    n_ge_050=int(s.tanimoto.ge(0.5).sum()),
                )
            )
        for k in range(16):
            j = assignment[assignment.cycle.eq(k)]
            yieldrows.append(
                dict(
                    target=t,
                    cycle=k,
                    assignments=len(j),
                    in_top1000=int(c.cycle.eq(k).sum()),
                )
            )
        full = r[r.status.eq("scored")]
        outcome = dict(
            target=t,
            eligible=pop.loc[t, "eligible"],
            **total,
            eligible_ranked=len(rt),
            clustered=len(c),
            nominated=len(assignment),
            threshold=threshold,
            initial_n=random["requested"],
            initial_joint=random["joint"],
            initial_pct=random["joint_pct"],
            acquired_n=active["requested"],
            acquired_scored=active["scored"],
            acquired_high=active["high"],
            acquired_joint=active["joint"],
            acquired_pct=active["joint_pct"],
            gain_pp=active["joint_pct"] - random["joint_pct"],
            late_joint=int(v.loc[v.cycle >= 13, "high_pass"].eq(True).sum()),
            late_assignments=int(assignment.cycle.ge(13).sum()),
            retained_top30=int((xydata.representative & xydata.top30).sum()),
            nomination_cutoff=c.CNNaffinity.min(),
            max_rank=assignment.nomination_rank.max(),
            chosen_above_vina_min=int((assignment.vina_energy > assignment.vina_min).sum()),
            fixed_candidates=int(assignment.fixed_passes.sum()),
            median_mcs_atoms=assignment.mcs_atoms.median(),
            median_fitted_rmsd=assignment.fitted_rmsd.median(),
            median_fixed_rmsd=assignment.fixed_rmsd.median(),
            hbond_pass=int(full.direction_ok.eq(True).sum()),
            fit_pass=int(full.fitted_ok.eq(True).sum()),
            fixed_pass=int(full.fixed_passes.eq(True).sum()),
            **accuracy(v),
        )
        overview.append(outcome)
    bins = pd.concat(sizebins, ignore_index=True)
    std = (
        bins[bins.supported]
        .groupby(["target", "phase"], sort=False)[
            ["acquired_size", "acquired_sum", "expected_high"]
        ]
        .sum()
        .reset_index()
    )
    std["observed_pct"] = 100 * std.acquired_sum / std.acquired_size
    std["standardized_initial_pct"] = 100 * std.expected_high / std.acquired_size
    std["delta_pp"] = std.observed_pct - std.standardized_initial_pct
    return {
        key: pd.DataFrame(rows)
        for key, rows in [
            ("summary", overview),
            ("rounds", allrounds),
            ("phases", phase),
            ("similarity", pairs),
            ("failures", fails),
            ("nominations_by_round", yieldrows),
        ]
    } | {
        "projection": pd.concat(projection, ignore_index=True),
        "size_strata": bins,
        "standardized": std,
    }


def run(base, out=None):
    tables = rebuild(base)
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        if out:
            df.to_csv(out / (name + ".csv"), index=False)
        else:
            v = read(base / "03_data" / (name + ".csv"))
            pd.testing.assert_frame_equal(df, v, rtol=1e-8, atol=1e-8, check_dtype=False)
    print("PASS", "generated" if out else "verified", len(tables), "tables")
    print(tables["summary"].T.to_string(header=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=PACKAGE)
    ap.add_argument(
        "--out",
        type=Path,
        help="Write regenerated tables to a chosen folder. Default: verify only.",
    )
    opts = ap.parse_args()
    run(opts.base, opts.out)
