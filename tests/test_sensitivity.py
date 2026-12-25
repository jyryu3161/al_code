"""The sensitivity analysis fixes pose and sample membership across alternatives."""

# ruff: noqa: E402
import numpy as np
import pytest

pd = pytest.importorskip("pandas")
from aldock.study.sensitivity import DEFAULT, LIMITS, compare_scores, variation


def test_gate_reconstructed_and_empty_reference_is_undefined():
    template = {key: {"a", "b"} for key in LIMITS}
    template[3.25, 130] = set()
    query = [{key: {"a"} for key in LIMITS}, {key: {"b"} for key in LIMITS}]
    raw = pd.DataFrame(
        dict(
            CID=["id1", "id2"],
            fitted_rmsd=[2.0, 2.01],
            direction_jaccard=[0.5, 0.5],
            passes=[True, False],
        )
    )
    query[0][3.25, 120] = {"c"}
    z = variation(raw, template, query).set_index(["distance_A", "angle_deg"])
    assert z.loc[DEFAULT, "passed"] == 1 and z.loc[(3.25, 120), "lost"] == 1
    assert not z.loc[(3.25, 130), "evaluable"] and np.isnan(z.loc[(3.25, 130), "passed"])
    raw["passes"] = True
    with pytest.raises(ValueError, match="Original contact rule"):
        variation(raw, template, query)


def test_maximum_pose_versus_first_and_energy_tie():
    frame = pd.DataFrame(
        dict(
            CID=["1", "2", "3"],
            heavy=[21, 22, 24],
            pose=[2, 1, 3],
            n_modes=[2, 1, 3],
            CNNaffinity=[8.0, 7.0, 6.0],
            affinity_pose1=[5.0, 7.0, 3.0],
            vina_min=[-8.0, -10.0, -9.0],
            vina_energy=[-8.0, -10.0, -7.0],
            fixed_passes=[True, False, False],
            passes=[True, True, False],
            mcs_fraction=[0.4, 0.5, 0.6],
            underdetermined=[False, True, False],
            mcs_status=["matched"] * 3,
        )
    )
    y = compare_scores(frame)
    assert y["different_from_first"] == 2 and y["energy_differs"] == 1
    assert y["fitted_not_fixed"] == 1 and y["top5_overlap"] == 0
    assert y["underdetermined_pass"] == 1 and y["median_cnn_increase"] == 3.0
    frame.loc[0, "affinity_pose1"] = 9.0
    with pytest.raises(ValueError, match="maximum"):
        compare_scores(frame)
