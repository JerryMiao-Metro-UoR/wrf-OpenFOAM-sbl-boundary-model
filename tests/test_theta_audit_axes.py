"""Small regression check for the Appendix B.1 off-screen autoscaling error."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import source_figures as source


def test_visible_geometry():
    # 500 K above the plot cannot set the displayed x scale.  The crossing at
    # 400 m must still be included even though no native node occurs there.
    values = source._visible_profile_x_values([290, 300, 320, 500], [20, 350, 450, 10000], 0, 400)
    assert np.min(values) == 290
    assert np.max(values) == 310
    # A line crossing both boundaries must contribute both intersections.
    np.testing.assert_allclose(
        np.sort(source._visible_profile_x_values([280, 330], [-100, 900], 0, 400)), [285, 305])
    # Missing data breaks a line; do not invent an intersection across the gap.
    np.testing.assert_array_equal(
        source._visible_profile_x_values([290, np.nan, 500], [20, 350, 10000], 0, 400), [290])


def test_shared_limits_and_exact_payload():
    cases = []
    for date in ("2024-01-01", "2024-01-02"):
        for segment in ("S1", "S2", "S3", "S4", "S5"):
            inputs = SimpleNamespace(
                initial_native_theta_k=np.array([290., 300., 320., 500.]),
                initial_native_height_m=np.array([20., 350., 450., 10000.]),
                initial_theta=np.array([289., 290., 310.]),
                surface_theta_k=np.array([289.]), wrf_theta2_k=np.array([289.5]))
            cases.append((date, segment, SimpleNamespace(domain_height_m=400.), inputs, 290.))
    base = SimpleNamespace(build_grid=lambda cfg: SimpleNamespace(z_primary=np.array([0., 20., 400.])))
    captured = {}
    old_save = source._save

    def capture(fig, stem):
        captured["limits"] = [ax.get_xlim() for ax in fig.axes]
        captured["native_curve"] = fig.axes[0].lines[0].get_xdata().copy()
        source.plt.close(fig)

    source._save = capture
    try:
        with TemporaryDirectory() as directory:
            stem = Path(directory) / "audit"
            source._theta_audit(cases, base, stem)
            metadata = json.loads(stem.with_suffix(".json").read_text())
            assert metadata["shared_theta_limits_K"] == [278., 312.]
            assert len(metadata["cases"]) == 10
            assert captured["limits"] == [(278., 312.)] * 10
            # Both actual curves and the export retain the original 500 K
            # point. Only the visible axes change.
            expected = cases[0][3].initial_native_theta_k
            np.testing.assert_array_equal(captured["native_curve"], expected)
            with np.load(stem.with_suffix(".npz")) as payload:
                np.testing.assert_array_equal(payload["case_00_native_theta_K"], expected)
    finally:
        source._save = old_save


if __name__ == "__main__":
    test_visible_geometry()
    test_shared_limits_and_exact_payload()
    print("PASS: visible geometry, boundary intersections, missing data, shared limits, exact payload")
