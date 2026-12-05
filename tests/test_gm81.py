import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

import gvpy as gv


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_calc_E_omg_southern_hemisphere_matches_northern():
    """Regression test: negative f gave log10 of a negative number and NaN spectra."""
    north = gv.gm81.calc_E_omg(N=2e-3, lat=30)
    south = gv.gm81.calc_E_omg(N=2e-3, lat=-30)
    assert np.isfinite(south.KE).all() and np.isfinite(south.PE).all()
    np.testing.assert_allclose(south.omega, north.omega)
    np.testing.assert_allclose(south.KE, north.KE)
    np.testing.assert_allclose(south.PE, north.PE)


def test_plot_E_omg_southern_hemisphere_matches_northern():
    _, omg_n, K_n, P_n = gv.gm81.plot_E_omg(N=2e-3, lat=30)
    _, omg_s, K_s, P_s = gv.gm81.plot_E_omg(N=2e-3, lat=-30)
    assert np.isfinite(K_s).all()
    np.testing.assert_allclose(omg_s, omg_n)
    np.testing.assert_allclose(K_s, K_n)
    np.testing.assert_allclose(P_s, P_n)


def test_plot_spectrum_southern_hemisphere():
    """The inertial frequency markers and GM curve match the northern hemisphere.

    Regression test: f < 0 in the south placed the f and 2f markers at negative
    frequencies and made the GM spectrum NaN.
    """
    time = np.datetime64("2025-01-01") + np.arange(2000) * np.timedelta64(1, "h")
    da = xr.DataArray(
        np.random.default_rng(0).normal(size=time.size), coords=dict(time=time)
    )
    ticks = []
    for lat in [30.0, -30.0]:
        ax = da.gv.plot_spectrum(lat=lat, N=2e-3)
        ticks.append(ax.child_axes[0].get_xticks())
        gm = next(line for line in ax.get_lines() if line.get_label() == "GM81")
        assert np.isfinite(gm.get_ydata()).all()
    np.testing.assert_allclose(ticks[1], ticks[0])
    assert (ticks[1] > 0).all()


def test_calc_E_omg_ke_plus_pe_is_munk_energy_spectrum():
    """KE + PE equals Munk's (1981, eq. 9.23a) energy spectrum F_e = b² N0 N E(omega, j), summed over modes."""
    N, lat = 2e-3, 30.0
    E = gv.gm81.calc_E_omg(N=N, lat=lat)
    f = abs(gv.ocean.inertial_frequency(lat))
    omg = E.omega.values[:, None]
    j = np.arange(1, 100)[None, :]
    Fe = (1.3e3**2 * 5.2e-3 * N * gv.gm81.E_omg_j(omg, j, f)).sum(axis=1)
    np.testing.assert_allclose(E.KE + E.PE, Fe, rtol=1e-12)


def test_calc_E_omg_uv_is_twice_ke():
    E = gv.gm81.calc_E_omg(N=2e-3, lat=30.0)
    np.testing.assert_allclose(E.UV, 2 * E.KE)


def test_plot_spectrum_gm_reference_complex_input_is_uv():
    """A complex u + iv series is compared with the u² + v² spectrum, a real one with KE."""
    time = np.datetime64("2025-01-01") + np.arange(1024) * np.timedelta64(1, "h")
    rng = np.random.default_rng(2)
    E = gv.gm81.calc_E_omg(N=2e-3, lat=30.0)
    for data, ref in ((rng.normal(size=time.size), E.KE),
                      (rng.normal(size=time.size) + 1j * rng.normal(size=time.size), E.UV)):
        ax = xr.DataArray(data, coords=dict(time=time)).gv.plot_spectrum(lat=30.0, N=2e-3)
        gm = next(line for line in ax.get_lines() if line.get_label() == "GM81")
        np.testing.assert_allclose(np.trapezoid(gm.get_ydata(), gm.get_xdata()),
                                   np.trapezoid(ref, E.omega), rtol=1e-6)
        plt.close("all")
