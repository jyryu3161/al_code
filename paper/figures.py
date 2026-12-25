"""Draw the four paper figures directly from the bundled, verified tables."""

import argparse
import json
from pathlib import Path

import art as p
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from recompute import check, read

DEFAULT = Path(__file__).resolve().parents[1]


def arrow(f, x, y, u, v, col=p.BLUE, w=1.05):
    f.add_artist(
        FancyArrowPatch(
            (x, y),
            (u, v),
            transform=f.transFigure,
            arrowstyle="-|>",
            mutation_scale=8.8,
            lw=w,
            color=col,
            shrinkA=0,
            shrinkB=0,
        )
    )


def rect(f, x, y, w, h, fc):
    f.add_artist(Rectangle((x, y), w, h, lw=0, facecolor=fc, transform=f.transFigure, zorder=-4))


def text(f, x, y, s, size=7.35, bold=False, c=p.INK, ha="left"):
    f.text(
        x,
        y,
        s,
        fontsize=size,
        weight="bold" if bold else "normal",
        color=c,
        ha=ha,
        va="center",
    )


def step(f, x, y, number, title, sub, desc):
    f.add_artist(Circle((x + 0.012, y), 0.0128, transform=f.transFigure, color=p.NAVY))
    text(f, x + 0.012, y - 0.0003, str(number), 6.5, True, "white", "center")
    text(f, x + 0.035, y, title, 8.05, True, p.NAVY)
    text(f, x, y - 0.034, sub, 7.35, True, p.INK)
    text(f, x, y - 0.058, desc, 7.15, False, p.SLATE)


def overview(data, out):
    info = read(data / "population.csv")
    settings = json.loads((data / "records/settings.json").read_text())
    schedule = read(data / "records/acquisition.csv")
    initial = schedule[schedule.cycle.eq(1)].set_index("target").training_before
    candidates = read(data.parent / "04_candidates/assay_candidates.csv")
    priority = candidates[candidates.selection_rank <= 10]
    check(
        priority.CID.nunique() == len(priority) == 20
        and priority.groupby("target").cluster.nunique().eq(10).all(),
        "purchase list",
    )
    for target in p.TARGETS:
        plan = settings[target]["primary_plan"]
        check(
            [
                plan[k]
                for k in [
                    "initial",
                    "batch",
                    "cycles_executed",
                    "cycles_for_weight_schedule",
                    "members",
                    "modes",
                    "box",
                    "clusters",
                    "top",
                ]
            ]
            == [4096, 2048, 15, 20, 5, 3, 20, 30, 1000],
            "plan",
        )
        np.testing.assert_allclose(
            schedule.loc[schedule.target == target, "alpha"],
            0.8 - 0.6 * np.arange(15) / 19,
        )
    check(info.target.tolist() == p.TARGETS and info.n_initial.eq(4096).all(), "targets")
    f = p.start(158)
    p.label_header(f, 0.969, "a", "Screening library and target-specific reference ligands")
    p.line(f, 0.026, 0.950, 0.976, 0.950)
    text(f, 0.036, 0.925, "Enamine Screening Collection", 7.85, True, p.NAVY)
    text(f, 0.368, 0.925, f"n = {info.raw.iat[0]:,}", 7.65, True)
    arrow(f, 0.523, 0.925, 0.559, 0.925)
    text(
        f,
        0.579,
        0.925,
        f"{info['unique'].iat[0]:,} distinct connectivity records",
        7.65,
        True,
    )
    text(
        f,
        0.036,
        0.891,
        "Morgan fingerprint, radius 2   •   1,024 bits   •   Tanimoto ≥ 0.10   •   Element compatibility",
        7.1,
        False,
        p.SLATE,
    )
    p.line(f, 0.5, 0.866, 0.5, 0.694)
    for i, t in enumerate(p.TARGETS):
        rec = info[info.target == t].iloc[0]
        x = 0.038 + 0.482 * i
        text(f, x, 0.846, t, 9.45, True, p.NAVY)
        desc = "8VF6  /  A1AAY" if not i else "Predicted complex  /  CHEMBL4790247"
        text(f, x + 0.096, 0.846, desc, 7.15, False, p.SLATE)
        smi = rec.reference_smiles
        ax = f.add_axes([x - 0.005, 0.694, 0.226, 0.14])
        p.draw_structure(ax, smi, width=500, height=300)
        text(f, x + 0.232, 0.795, f"{rec.eligible:,}", 11.3, True, [p.BLUE, p.RED][i])
        text(f, x + 0.232, 0.769, "eligible structures", 7.3, False, p.SLATE)
        text(f, x + 0.232, 0.733, f"{rec.n_initial:,} initial requests", 7.3, True)
        text(
            f,
            x + 0.232,
            0.708,
            f"{rec.panel_eligible:,} panel + {rec.uniform:,} random"
            if rec.panel_eligible
            else "Random sampling",
            6.9,
            False,
            p.SLATE,
        )
    text(
        f,
        0.038,
        0.669,
        f"Initial training sets include {initial['STK33']:,} template matches for STK33 and {initial['MAP2K4']:,} for MAP2K4.",
        7.0,
        False,
        p.SLATE,
    )
    p.line(f, 0.026, 0.646, 0.976, 0.646)
    p.label_header(f, 0.613, "b", "Active learning with fixed-coordinate GNINA rescoring")
    text(f, 0.961, 0.620, "15 rounds per target", 7.5, True, p.BLUE, "right")
    left = 0.074
    middle = 0.383
    right = 0.697
    step(
        f,
        left,
        0.566,
        1,
        "Dock with Vina",
        "Up to 3 poses per molecule",
        "20 Å cubic search box",
    )
    step(
        f,
        middle,
        0.566,
        2,
        "Score every pose",
        "Maximum CNNaffinity",
        "Break ties by Vina pose order",
    )
    step(
        f,
        right,
        0.566,
        3,
        "Check the selected pose",
        "Fitted MCS RMSD ≤ 2 Å",
        "H-bond residue Jaccard ≥ 0.30",
    )
    arrow(f, 0.293, 0.538, 0.359, 0.538)
    arrow(f, 0.605, 0.538, 0.673, 0.538)
    arrow(f, 0.82, 0.485, 0.82, 0.434)
    rect(f, 0.148, 0.445, 0.536, 0.046, "#ECF4F8")
    text(
        f,
        0.413,
        0.468,
        "A = (1 − α) N(μ) + α N(σ)    •    α = 0.8 − 0.6 (round − 1) / 19",
        8,
        True,
        p.NAVY,
        "center",
    )
    step(
        f,
        right,
        0.404,
        4,
        "Fit five D-MPNNs",
        "Independent initial weights",
        "Up to 2,048 additions per round",
    )
    step(
        f,
        middle,
        0.404,
        5,
        "Predict the remaining pool",
        "Ensemble mean μ and SD σ",
        "Scale over all unqueried entries",
    )
    step(
        f,
        left,
        0.404,
        6,
        "Select the next batch",
        "Top 4,096 by A",
        "No repeated requests",
    )
    arrow(f, 0.673, 0.379, 0.605, 0.379)
    arrow(f, 0.359, 0.379, 0.293, 0.379)
    p.line(f, 0.060, 0.377, 0.036, 0.377, p.BLUE, 1.05)
    p.line(f, 0.036, 0.377, 0.036, 0.538, p.BLUE, 1.05)
    arrow(f, 0.036, 0.538, 0.061, 0.538)
    p.line(f, 0.026, 0.307, 0.976, 0.307)
    p.label_header(f, 0.272, "c", "Selection for experimental testing")
    text(
        f,
        0.037,
        0.235,
        "Rank template-passing Enamine molecules by maximum CNNaffinity. Select the highest score in each cluster.",
        7.35,
    )
    text(f, 0.037, 0.184, "Top 1,000", 12.3, True, p.BLUE)
    text(f, 0.037, 0.152, "Include cutoff ties", 7.1, False, p.SLATE)
    arrow(f, 0.201, 0.181, 0.249, 0.181)
    text(f, 0.269, 0.184, "UMAP", 12.3, True, p.BLUE)
    text(f, 0.269, 0.152, "2,048-bit Morgan fingerprints", 7.1, False, p.SLATE)
    text(f, 0.269, 0.128, "Jaccard distance, 50 dimensions", 7.1, False, p.SLATE)
    arrow(f, 0.510, 0.181, 0.557, 0.181)
    text(f, 0.58, 0.184, "30 clusters", 12.3, True, p.BLUE)
    text(f, 0.58, 0.152, "k-means", 7.1, False, p.SLATE)
    text(f, 0.58, 0.128, "1 per cluster", 7.1, False, p.SLATE)
    arrow(f, 0.751, 0.181, 0.789, 0.181)
    text(f, 0.805, 0.184, "30 per target", 11.2, True, p.GREEN)
    text(f, 0.805, 0.152, "10 prioritized", 7.4, True, p.SLATE)
    text(f, 0.805, 0.128, "20 in reserve", 7.1, False, p.SLATE)
    p.line(f, 0.036, 0.093, 0.968, 0.093, p.LIGHT, 0.7)
    text(
        f,
        0.037,
        0.057,
        f"{len(candidates)} target–compound assignments cover {candidates.CID.nunique()} distinct products. The {priority.CID.nunique()} compounds prioritized for purchase are distinct.",
        7.05,
        False,
        p.SLATE,
    )
    p.finish(f, 1, out)


COL = [p.BLUE, p.RED]


def cyc(ax):
    ax.set(xlim=(0.45, 15.55), xticks=range(1, 16, 2), xlabel="Acquisition round")
    p.grid(ax)


def top(f, x, y, letter, title, note=""):
    text(f, x - 0.069, y, letter, 9.7, True)
    text(f, x, y, title, 8.5, True, p.NAVY)
    if note:
        text(f, x, y - 0.035, note, 7, False, p.SLATE)


def target_lines(f, rect, r, key, ylabel, lim, ticks):
    ax = f.add_axes(rect)
    for i, t in enumerate(p.TARGETS):
        s = r[(r.target == t) & (r.cycle > 0)]
        ax.plot(
            s.cycle,
            s[key],
            color=COL[i],
            marker="o" if i == 0 else "s",
            ms=3.5,
            markeredgewidth=0.85,
            markerfacecolor="white" if i == 0 else COL[i],
            ls="-" if i == 0 else "--",
            lw=1.15,
            label=t,
        )
    cyc(ax)
    ax.set(ylim=lim, yticks=ticks, ylabel=ylabel)
    return ax


def predictions(data, out):
    f = p.start(145)
    r = read(data / "rounds.csv")
    summary = read(data / "summary.csv").set_index("target")
    edges = np.linspace(2, 9, 71)
    matrices = []
    cm = LinearSegmentedColormap.from_list(
        "ink_blues", ["#E3EFF6", "#A6CEE4", "#439BCA", "#12679F", "#0D3057"]
    )
    for t in p.TARGETS:
        a = pd.read_csv(
            data / "records" / f"{t}_requests.csv.gz",
            usecols=["cycle", "mu", "CNNaffinity"],
        )
        a = a[a.cycle.gt(0) & a.CNNaffinity.notna()]
        counts = np.histogram2d(a.CNNaffinity, a.mu, bins=(edges, edges))[0]
        check(
            int(counts.sum()) == len(a) == summary.loc[t, "acquired_scored"],
            "density coverage",
        )
        matrices.append(counts.T)
    upper = 10 ** np.ceil(np.log10(max(h.max() for h in matrices)))
    for i, t in enumerate(p.TARGETS):
        x = 0.108 + i * 0.435
        ax = f.add_axes([x, 0.534, 0.316, 0.316 * 180 / 145])
        stat = summary.loc[t]
        top(f, x, 0.970, "ab"[i], t + "   ·   n = " + f"{int(stat.acquired_scored):,}")
        mesh = ax.pcolormesh(
            edges,
            edges,
            np.ma.masked_equal(matrices[i], 0),
            cmap=cm,
            norm=LogNorm(vmin=1, vmax=upper),
            rasterized=False,
            linewidth=0,
            antialiased=False,
        )
        ax.plot([2, 9], [2, 9], ls=(0, (4, 3)), color="#515F6B", lw=0.8)
        ax.set(
            xlim=(2, 9),
            ylim=(2, 9),
            xticks=range(2, 10),
            yticks=range(2, 10),
            xlabel="GNINA maximum CNNaffinity",
            ylabel="D-MPNN prediction",
        )
        ax.text(
            0.038,
            0.956,
            f"Spearman ρ = {stat.rho:.3f}\nMAE = {stat.mae:.3f}",
            transform=ax.transAxes,
            va="top",
            fontsize=7,
            linespacing=1.35,
        )
    cb = f.colorbar(
        mesh,
        cax=f.add_axes([0.901, 0.591, 0.015, 0.277]),
        ticks=np.power(10, np.arange(int(np.log10(upper)) + 1)),
    )
    cb.ax.set_yticklabels([f"{int(10**i):,}" for i in range(int(np.log10(upper)) + 1)])
    cb.outline.set_visible(False)
    cb.ax.minorticks_off()
    cb.ax.yaxis.set_label_position("left")
    cb.set_label("Molecules per bin", labelpad=5)
    top(
        f,
        0.106,
        0.404,
        "c",
        "Ensemble spread",
        "All requested molecules per round (n = 4,096)",
    )
    top(f, 0.591, 0.404, "d", "Prediction error", "Scored molecules in each round")
    xy = [0.105, 0.106, 0.366, 0.220]
    ax = target_lines(
        f,
        xy,
        r,
        "mean_spread",
        "Mean ensemble SD",
        (0.09, 0.26),
        [0.10, 0.15, 0.20, 0.25],
    )
    target_lines(
        f,
        [0.59, *xy[1:]],
        r,
        "mae",
        "Mean absolute error",
        (0.40, 0.80),
        [0.40, 0.50, 0.60, 0.70, 0.80],
    )
    for a in f.axes[-2:]:
        a.yaxis.set_major_formatter(p.mpl.ticker.FormatStrFormatter("%.2f"))
    handles, labels = ax.get_legend_handles_labels()
    f.legend(
        handles,
        labels,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.525, 0.009),
        fontsize=7.3,
        handlelength=2.7,
        columnspacing=3.2,
    )
    p.finish(f, 2, out)


def yields(data, out):
    f = p.start(129)
    r = read(data / "rounds.csv")
    sm = read(data / "summary.csv").set_index("target")
    for i, t in enumerate(p.TARGETS):
        x = 0.105 + i * 0.48
        sub = r[(r.target == t) & (r.cycle > 0)]
        base = sm.loc[t, "initial_pct"]
        c = COL[i]
        top(
            f,
            x,
            0.956,
            "ab"[i],
            t + f"   ·   threshold {sm.loc[t, 'threshold']:.3f}",
            "Requests per round, n = 4,096",
        )
        ax = f.add_axes([x, 0.589, 0.365, 0.286])
        cyc(ax)
        ax.set(ylim=(0, 55), yticks=range(0, 51, 10), ylabel="Share of requests (%)")
        ax.bar(
            sub.cycle,
            sub.high_pct,
            width=0.73,
            color="#C7D2DC",
            edgecolor="none",
            label="High score, template fail",
        )
        ax.bar(
            sub.cycle,
            sub.joint_pct,
            width=0.73,
            color=c,
            edgecolor="none",
            label="High score, template pass",
        )
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(0.008, 1.015),
            handlelength=1.2,
            labelspacing=0.4,
        )
        top(
            f,
            x,
            0.46,
            "cd"[i],
            t + "   ·   cumulative yield",
            "High score and template pass, rounds 1 to t",
        )
        ax = f.add_axes([x, 0.113, 0.365, 0.269])
        cyc(ax)
        ax.set(ylim=(0, 10), yticks=range(0, 11, 2), ylabel="Cumulative share (%)")
        ax.axhline(base, color=p.SLATE, linewidth=0.95, ls=(0, (4, 2)))
        ax.text(
            0.85,
            base + 0.34,
            f"Initial random sample   {base:.2f}%",
            ha="left",
            va="bottom",
            color=p.SLATE,
            fontsize=7,
        )
        ax.plot(
            sub.cycle,
            sub.cum_joint_pct,
            color=c,
            marker="os"[i],
            ms=3.6,
            mec=c,
            mew=0.9,
            mfc="white",
            lw=1.35,
        )
        last = sub.cum_joint_pct.iat[-1]
        ax.text(
            14.46,
            last + 0.21,
            f"{last:.2f}%",
            ha="right",
            va="center",
            color=c,
            fontsize=8,
            weight="bold",
        )
    p.finish(f, 3, out)


def diversity(data, out):
    f = p.start(134)
    xy = read(data / "projection.csv")
    sim = read(data / "pairwise_similarity.csv")
    candidates = read(data.parent / "04_candidates/assay_candidates.csv")
    for i, t in enumerate(p.TARGETS):
        x = 0.104 + i * 0.48
        c = COL[i]
        r = xy[xy.target == t]
        all30 = r[r.top30]
        rep = r[r.representative]
        selection = candidates[(candidates.target == t) & (candidates.selection_rank <= 10)]
        priority = rep[rep.CID.isin(selection.CID)]
        reserve = rep[~rep.CID.isin(selection.CID)]
        check(
            len(priority) == 10 and priority.cluster.nunique() == 10 and len(reserve) == 20,
            "priority and reserve counts",
        )
        check(
            len(r) == 1000 and len(all30) == len(rep) == 30,
            "incorrect number of markers",
        )
        top(
            f,
            x,
            0.954,
            "ab"[i],
            t + "   ·   n = 1,000",
            "Projection of the 50-dimensional UMAP embedding",
        )
        ax = f.add_axes([x, 0.566, 0.366, 0.315])
        # Hollow circles and crosses remain visible on top of one another.
        ax.scatter(r.PC1, r.PC2, s=7, lw=0, color="#CCD4DC", zorder=1)
        ax.scatter(
            reserve.PC1,
            reserve.PC2,
            s=30,
            ec=c,
            lw=0.98,
            fc="none",
            zorder=2,
            label="Reserve (20)",
        )
        ax.scatter(
            priority.PC1,
            priority.PC2,
            s=38,
            ec=c,
            fc=c,
            lw=0.85,
            zorder=3,
            label="Priority (10)",
        )
        ax.scatter(
            all30.PC1,
            all30.PC2,
            s=9,
            marker="x",
            c=p.NAVY,
            lw=0.8,
            zorder=4,
            label="Top 30 by score",
        )
        ax.margins(x=0.06, y=0.09)
        ax.set(
            xlabel=f"PC1 ({r.var1_pct.iat[0]:.1f}%)",
            ylabel=f"PC2 ({r.var2_pct.iat[0]:.1f}%)",
        )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.26),
            ncol=3,
            handletextpad=0.14,
            handlelength=1.0,
            columnspacing=0.69,
            fontsize=6.65,
        )
        top(
            f,
            x,
            0.401,
            "cd"[i],
            t + "   ·   pairwise similarity",
            "20 highest similarities among 435 pairs per set",
        )
        ax = f.add_axes([x, 0.096, 0.366, 0.236])
        pairs = sim[sim.target == t]
        ax.axhline(0.50, lw=0.8, ls=(0, (3, 2)), color=p.SLATE)
        for group, label, marker, color, face in [
            ("unclustered", "Top 30 by score", "x", p.NAVY, p.NAVY),
            ("representatives", "Cluster representatives", "o", c, "white"),
        ]:
            a = pairs[pairs.method == group].sort_values("tanimoto", ascending=False)
            check(len(a) == 435, "pair set")
            ax.plot(
                range(1, 21),
                a.tanimoto[:20],
                marker=marker,
                ms=3.9,
                lw=1.1,
                color=color,
                mew=0.9,
                mfc=face,
                label=label,
            )
        ax.set(
            xlim=(0.55, 20.45),
            xticks=[1, 5, 10, 15, 20],
            ylim=(0.15, 0.72),
            yticks=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            ylabel="Tanimoto similarity",
            xlabel="Pair rank within each set",
        )
        p.grid(ax)
        ax.legend(loc="upper right", bbox_to_anchor=(1, 1.015), labelspacing=0.36, ncol=1)
    p.finish(f, 4, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DEFAULT / "03_data")
    cli.add_argument("--out", type=Path, default=Path.cwd() / "redrawn")
    cli.add_argument("--only", nargs="+", type=int, choices=[1, 2, 3, 4], default=[1, 2, 3, 4])
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for i, func in enumerate([overview, predictions, yields, diversity], 1):
        if i in args.only:
            func(args.data, args.out)
