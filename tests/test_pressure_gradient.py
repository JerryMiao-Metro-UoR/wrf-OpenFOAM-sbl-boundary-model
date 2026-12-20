"""Independent synthetic scientific checks; not real WRF results or deliverables."""
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modules"))
import xarray as xr
from wrf_pressure_gradient import diagnose_geostrophic


RD = 287.0
CP = 1004.0
G = 9.81
R = 6370000.0
F = 1.0e-4
AIR_T = 280.0


def artificial_wrf(*, slope=(.001, -.002), terrain=None,
                   basis=((1000., 0.), (0., 1000.)), q=0.,
                   include_water=True, lon0=20.):
    """Make a 5 x 5 WRF-like domain with analytical earth-relative pressure.

    Native mass heights lie at 100, 400, 800, 1300 m AGL. Pressure is a
    hydrostatic exponential plus a small specified horizontal linear term.
    The terrain-only case (slope=0) has exactly log-linear vertical pressure,
    providing a strict test against differentiating on terrain-following levels.
    """
    jj, ii = np.meshgrid(np.arange(5) - 2, np.arange(5) - 2, indexing="ij")
    x = ii * basis[0][0] + jj * basis[1][0]
    y = ii * basis[0][1] + jj * basis[1][1]
    lat = 45. + np.rad2deg(y / R)
    lon = lon0 + np.rad2deg(x / (R * np.cos(np.deg2rad(45.))))
    lon = (lon + 180.) % 360. - 180.
    hgt = np.zeros((5, 5)) if terrain is None else np.asarray(terrain, float)
    interfaces = hgt[None] + np.array([0., 200., 600., 1000., 1600.])[:, None, None]
    zmass = (interfaces[:-1] + interfaces[1:]) / 2
    p = 100000. * np.exp(-G * zmass / (RD * AIR_T))
    p += slope[0] * x[None] + slope[1] * y[None]
    theta = AIR_T * (100000. / p) ** (RD / CP)
    field3d = ("Time", "bottom_top", "south_north", "west_east")
    field2d = ("Time", "south_north", "west_east")
    ds = xr.Dataset({
        "PH": (("Time", "bottom_top_stag", "south_north", "west_east"),
               np.zeros_like(interfaces[None])),
        "PHB": (("Time", "bottom_top_stag", "south_north", "west_east"),
                G * interfaces[None]),
        "P": (field3d, (p - 90000.)[None]),
        "PB": (field3d, np.full_like(p[None], 90000.)),
        "T": (field3d, (theta - 300.)[None]),
        "HGT": (field2d, hgt[None]),
        "XLAT": (field2d, lat[None]),
        "XLONG": (field2d, lon[None]),
    }, attrs={"DX": 999999., "DY": 999999.})
    if include_water:
        ds["QVAPOR"] = (field3d, np.full_like(p[None], q))
    return ds


def selection(ds, *, j=2, i=2):
    return {"j0": j, "j1": j + 1, "i0": i, "i1": i + 1,
            "mask2d": np.ones((1, 1), bool),
            "actual_lat_mean_deg": float(ds.XLAT.values[0, j, i]),
            "selected_cell_count": 1}


def diagnose(ds, **kw):
    return diagnose_geostrophic(ds, 0, selection(ds), segment_f=F, **kw)


class TestGeostrophicPressureGradient(unittest.TestCase):
    def test_flat_known_pressure_slopes_sign_magnitude_and_density(self):
        ds = artificial_wrf()
        result = diagnose(ds)
        p400 = 100000. * np.exp(-G * 400 / (RD * AIR_T))
        rho = p400 / (RD * AIR_T)
        ax, ay = -.001 / rho, .002 / rho
        # Local grid geometry, rather than deliberately wrong DX/DY, controls
        # the pressure-gradient distance in this fixture.
        np.testing.assert_allclose(result["mean_pressure_acceleration_east_m_s2"], ax, rtol=2e-5)
        np.testing.assert_allclose(result["mean_pressure_acceleration_north_m_s2"], ay, rtol=2e-5)
        np.testing.assert_allclose(result["ug_m_s"], ay / F, rtol=2e-5)
        np.testing.assert_allclose(result["vg_m_s"], -ax / F, rtol=2e-5)
        self.assertGreater(result["ug_m_s"], 0.)
        self.assertGreater(result["vg_m_s"], 0.)

    def test_hydrostatic_terrain_does_not_generate_horizontal_pressure_force(self):
        jj, ii = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
        terrain = 55 * ii + 32 * jj + 12 * ii * jj
        ds = artificial_wrf(slope=(0., 0.), terrain=terrain)
        result = diagnose(ds)
        self.assertLess(abs(result["ug_m_s"]), 1e-7)
        self.assertLess(abs(result["vg_m_s"]), 1e-7)

    def test_rotated_nonorthogonal_grid_recovers_geographic_components(self):
        ds = artificial_wrf(basis=((800., 600.), (-150., 1100.)))
        result = diagnose(ds)
        reference = diagnose(artificial_wrf())
        np.testing.assert_allclose([result["ug_m_s"], result["vg_m_s"]],
                                   [reference["ug_m_s"], reference["vg_m_s"]], rtol=2e-5)

    def test_antimeridian_wrap_does_not_change_gradient(self):
        result = diagnose(artificial_wrf(lon0=179.995))
        reference = diagnose(artificial_wrf(lon0=20.))
        np.testing.assert_allclose([result["ug_m_s"], result["vg_m_s"]],
                                   [reference["ug_m_s"], reference["vg_m_s"]], rtol=2e-5)

    def test_moist_density_and_absent_water_dry_fallback(self):
        dry = diagnose(artificial_wrf(q=0.))
        moist = diagnose(artificial_wrf(q=.02))
        # QVAPOR is a mixing ratio, not specific humidity; exact virtual
        # temperature factor is (1 + r / epsilon) / (1 + r).
        expected_factor = (1 + .02 / .622) / 1.02
        np.testing.assert_allclose(moist["ug_m_s"] / dry["ug_m_s"], expected_factor, rtol=1e-4)
        np.testing.assert_allclose(moist["vg_m_s"] / dry["vg_m_s"], expected_factor, rtol=1e-4)
        with warnings.catch_warnings(record=True):
            fallback = diagnose(artificial_wrf(include_water=False))
        np.testing.assert_allclose(fallback["ug_m_s"], dry["ug_m_s"], rtol=1e-12)
        np.testing.assert_allclose(fallback["vg_m_s"], dry["vg_m_s"], rtol=1e-12)

    def test_missing_neighbor_fails_instead_of_extrapolating(self):
        ds = artificial_wrf()
        with self.assertRaises(ValueError):
            diagnose_geostrophic(ds, 0, selection(ds, j=0, i=0), segment_f=F)

    def test_neighbor_below_lowest_mass_level_fails(self):
        terrain = np.zeros((5, 5))
        terrain[2, 3] = 500.
        ds = artificial_wrf(terrain=terrain)
        with self.assertRaises(ValueError):
            diagnose(ds)

    def test_reference_above_profile_fails(self):
        ds = artificial_wrf()
        with self.assertRaises(ValueError):
            diagnose(ds, reference_agl_m=1700.)

    def test_missing_or_invalid_pressure_fails(self):
        ds = artificial_wrf()
        with self.assertRaises((KeyError, ValueError)):
            diagnose(ds.drop_vars("PB"))
        ds["P"].values[0, 1, 2, 3] = np.nan
        with self.assertRaises(ValueError):
            diagnose(ds)

    def test_zero_coriolis_fails(self):
        ds = artificial_wrf()
        with self.assertRaises(ValueError):
            diagnose_geostrophic(ds, 0, selection(ds), segment_f=0.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
