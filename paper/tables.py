"""Generate the numeric tables used by the article and the supporting document."""

import argparse
import csv
from pathlib import Path

from recompute import PACKAGE, TARGETS, read


def number(n):
    return f"{int(n):,}"


def energy(x):
    return f"{x:.3f}".replace("-", "−")


def entries(base=PACKAGE):
    d = base / "03_data"
    summary = read(d / "summary.csv").set_index("target")
    candidates = read(base / "04_candidates/assay_candidates.csv")
    tables = {}

    def table(key, caption, labels, widths, rows):
        assert len(labels) == len(widths) and all(len(v) == len(labels) for v in rows)
        tables[key] = (caption, labels, widths, rows)

    rows = []
    for label, f in [
        ("도킹 요청", "requested"),
        ("GNINA 채점 성공", "scored"),
        ("미채점", "failed"),
        ("수소결합 잔기 기준 충족", "hbond_pass"),
        ("정렬 후 RMSD 기준 충족", "fit_pass"),
        ("두 조건 모두 충족", "passed"),
        ("좌표계 고정 시 두 조건 모두 충족", "fixed_pass"),
        ("최종 순위에 포함한 공급자 제품", "eligible_ranked"),
        ("군집별 대표", "nominated"),
    ]:
        rows.append([label] + [number(summary.loc[t, f]) for t in TARGETS])
    table(
        "1",
        "표 1. 표적별 도킹 결과와 주형 조건을 충족한 분자 수",
        ["항목", *TARGETS],
        [54, 23, 23],
        rows,
    )
    ref = read(d / "reference_production.csv")
    rows = [
        [
            g.target,
            str(g.replicate),
            str(g.pose),
            f"{g.rmsd:.3f}",
            f"{g.CNNaffinity:.4f}",
            energy(g.vina_energy),
        ]
        for g in ref[ref.selected_cnn].itertuples()
    ]
    table(
        "S1",
        "보충표 S1. 기준 리간드 재도킹에서 최고 CNNaffinity를 얻은 포즈",
        ["표적", "반복", "포즈", "RMSD (Å)", "CNNaffinity", "Vina 에너지"],
        [20, 10, 10, 18, 21, 21],
        rows,
    )
    r = read(d / "rounds.csv").merge(
        read(d / "nominations_by_round.csv"), on=["target", "cycle"], validate="1:1"
    )
    rows = [
        [
            v.target,
            str(v.cycle),
            number(v.scored),
            number(v.failed),
            number(v.passed),
            number(v.high),
            number(v.joint),
            f"{v.joint_pct:.2f}",
            str(v.assignments),
        ]
        for v in r.itertuples()
    ]
    table(
        "S2",
        "보충표 S2. 도킹부터 최종 실험 후보 선정까지의 회차별 집계",
        [
            "표적",
            "회차",
            "채점",
            "미채점",
            "주형 통과",
            "고득점",
            "동시 충족",
            "비율(%)",
            "대표",
        ],
        [15, 7, 10, 10, 13, 11, 13, 13, 8],
        rows,
    )
    std = read(d / "standardized.csv")
    stages = read(d / "phases.csv").set_index(["target", "phase"])
    rows = []
    for v in std[~std.phase.eq("rounds_13_15")].itertuples():
        _, a, b = v.phase.split("_")
        rows.append(
            [
                v.target,
                f"{int(a)}∼{int(b)}",
                number(stages.loc[(v.target, v.phase), "median_heavy"]),
                number(v.acquired_size),
                number(v.acquired_sum),
                f"{v.standardized_initial_pct:.2f}",
                f"{v.observed_pct:.2f}",
                f"{v.delta_pp:+.2f}".replace("-", "−"),
            ]
        )
    table(
        "S3",
        "보충표 S3. 중원자 수에 따라 표준화한 고득점 비율",
        [
            "표적",
            "회차",
            "중원자¹",
            "공통 구간²",
            "고득점",
            "초기(%)",
            "관측(%)",
            "차이(%p)",
        ],
        [15, 10, 11, 14, 11, 13, 13, 13],
        rows,
    )
    for i, t in enumerate(TARGETS, 4):
        rows = [
            [
                f"{v.selection_rank:02d}",
                v.CID,
                "1순위" if v.selection_rank <= 10 else "예비",
                str(v.cluster),
                str(v.nomination_rank),
                str(v.cycle),
                str(int(v.pose)),
                f"{v.CNNaffinity:.4f}",
                energy(v.vina_energy),
                energy(v.vina_min),
            ]
            for v in candidates[candidates.target.eq(t)].itertuples()
        ]
        table(
            "S" + str(i),
            f"보충표 S{i}. {t} 군집 대표 30종의 구매 구분과 포즈별 점수",
            [
                "대표",
                "제품 ID",
                "구매",
                "군집",
                "군집 전",
                "회차",
                "포즈",
                "CNNaffinity",
                "선택 E",
                "최저 E",
            ],
            [7, 17, 9, 7, 10, 6, 6, 14, 12, 12],
            rows,
        )
    metrics = read(d / "selection/method_comparison.csv")
    rows = []
    for t in TARGETS:
        for method, label in [
            ("score_only", "점수 상위"),
            ("representatives", "대표 상위"),
        ]:
            x = metrics[(metrics.target == t) & (metrics.method == method)].iloc[0]
            rows.append(
                [
                    t,
                    label,
                    str(int(x.distinct30)),
                    str(int(x.frameworks)),
                    f"{x['mean']:.3f}",
                    f"{x['median']:.3f}",
                    f"{x.maximum:.3f}",
                    str(int(x["last"])),
                ]
            )
    table(
        "S6",
        "보충표 S6. 표적별 점수 상위 10종과 군집 대표 상위 10종의 구조 및 점수",
        [
            "표적",
            "선정 기준",
            "군집 수",
            "골격 수",
            "평균 점수",
            "중앙값",
            "최댓값",
            "최하 순위",
        ],
        [14, 16, 11, 11, 14, 11, 11, 12],
        rows,
    )
    return tables


def write(base, out):
    out.mkdir(parents=True, exist_ok=True)
    for key, (_caption, header, _widths, rows) in entries(base).items():
        filename = out / f"Table_{key}.csv"
        with filename.open("w", encoding="utf-8-sig", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(header)
            w.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=PACKAGE)
    cli.add_argument("--out", type=Path, default=Path.cwd() / "redrawn_tables")
    args = cli.parse_args()
    write(args.base, args.out)
