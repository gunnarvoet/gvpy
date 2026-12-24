from pathlib import Path

import gsw
import numpy as np
import pytest
import xarray as xr

import gvpy


def test_nsqfcn_matches_gsw_nsquared_on_smooth_profile():
    p = np.arange(0, 5000, 1.0)
    t = 4 - 0.0006 * p
    s = 34.5 + 0.0001 * p
    lon, lat = -150.0, 30.0
    n2, pout = gvpy.ocean.nsqfcn(s, t, p, p0=0, dp=10, lon=lon, lat=lat)
    # gsw over the same pressure windows as nsqfcn
    pwin = np.append(pout - 5, pout[-1] + 5)
    swin, twin = np.interp(pwin, p, s), np.interp(pwin, p, t)
    SA = gsw.SA_from_SP(swin, pwin, lon, lat)
    CT = gsw.CT_from_t(SA, twin, pwin)
    n2_gsw, p_mid = gsw.Nsquared(SA, CT, pwin, lat)
    np.testing.assert_allclose(pout, p_mid)
    np.testing.assert_allclose(n2, n2_gsw, rtol=1e-3)


def test_nsqfcn_coarse_profile_returns_finite_n2():
    # 6 dbar spacing with dp=10 used to build np.hanning(2), all zeros
    p = np.arange(0, 1000.5, 6.0)
    t = 20 - 16 * p / 1000
    s = 34 + p / 1000
    n2, pout = gvpy.ocean.nsqfcn(s, t, p, p0=0, dp=10, lon=-125.0, lat=45.0)
    assert np.isfinite(n2).all()


def test_nsqfcn_all_nan_returns_nan():
    """Regression test: the no-good-data branch fell through and raised IndexError."""
    p = np.arange(0, 100.0)
    nan = np.full_like(p, np.nan)
    n2, pout = gvpy.ocean.nsqfcn(nan, nan, p, p0=0, dp=10, lon=0, lat=45)
    assert np.isnan(n2) and np.isnan(pout)


def test_tzfcn_all_nan_returns_nan_of_input_shape():
    """Regression test: the no-good-data branch fell through and raised."""
    z = np.arange(0, 100.0)
    tz = gvpy.ocean.tzfcn(np.full_like(z, np.nan), z, z0=0, dz=10)
    assert tz.shape == z.shape
    assert np.isnan(tz).all()


def test_tzfcn_non_monotonic_returns_nan(capsys):
    """Regression test: the non-monotonic branch raised UnboundLocalError."""
    z = np.concatenate([np.arange(0, 40.0), np.arange(20, 80.0)])
    tz = gvpy.ocean.tzfcn(10 - z / 100, z, z0=0, dz=5)
    assert "not monotonic" in capsys.readouterr().out
    assert tz.shape == z.shape
    assert np.isnan(tz).all()


def test_wind_stress_scalar_matches_array():
    """Regression test: scalar wind raised ValueError on np.where of a 0-d array."""
    u = np.array([0.5, 2.0, 5.0, 12.0])
    v = np.zeros_like(u)
    tx, ty = gvpy.ocean.wind_stress(u, v)
    for ui, txi in zip(u, tx):
        txs, tys = gvpy.ocean.wind_stress(ui, 0.0)
        assert np.ndim(txs) == 0
        assert txs == txi
        assert tys == 0


def test_smith_sandwell_all_returns_whole_dataset(tmp_path, monkeypatch):
    """Regression test: the default lon='all' was wrapped into a list and never matched."""
    d = tmp_path / "Data/bathymetry/smith_sandwell"
    d.mkdir(parents=True)
    topo = xr.DataArray(
        -np.arange(12.0).reshape(3, 4),
        coords=dict(lat=[-1.0, 0.0, 1.0], lon=[0.0, 90.0, 180.0, 270.0]),
        dims=("lat", "lon"),
        name="z",
    )
    topo.to_netcdf(d / "SRTM15_V2.6.nc", engine="netcdf4")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    b = gvpy.ocean.smith_sandwell()
    assert b.shape == (3, 4)
    np.testing.assert_array_equal(b.lon, [-180.0, -90.0, 0.0, 90.0])


def test_eps_overturn2_runs():
    """Regression test: np.alen was removed from numpy."""
    p = np.arange(0, 500.0)
    t = 20 - 10 * p / 500
    t[100:120] = t[100:120][::-1]
    s = np.full_like(p, 35.0)
    z = -gsw.z_from_p(p, 45)
    out = gvpy.ocean.eps_overturn2(p, z, t, s, 0, 45)
    assert len(out["Lt"]) == len(p)


def test_bathy_section_meridional_segment():
    """Regression test: np.int was removed from numpy."""
    bathy = xr.DataArray(
        -np.ones((11, 11)),
        coords=dict(lat=np.linspace(0, 1, 11), lon=np.linspace(0, 1, 11)),
        dims=("lat", "lon"),
    )
    gvpy.ocean.bathy_section(bathy, np.array([0.5, 0.5]), np.array([0.1, 0.9]), res=0.1)


def test_nsqfcn_sort_uses_pressure_for_absolute_salinity(monkeypatch):
    """Regression test: sort=True passed temperature as pressure to SA_from_SP."""
    p = np.arange(0, 1000.5, 0.5)
    t = 20 - 16 * p / 1000
    s = 34 + p / 1000
    calls = []
    SA_from_SP = gsw.SA_from_SP

    def spy(SP, pressure, lon, lat):
        calls.append(np.asarray(pressure))
        return SA_from_SP(SP, pressure, lon, lat)

    monkeypatch.setattr(gsw, "SA_from_SP", spy)
    n2, pout = gvpy.ocean.nsqfcn(s, t, p, p0=0, dp=10, lon=-125, lat=45, sort=True)
    # the sorting call gets the full filtered pressure profile
    assert any(c.size == p.size and np.allclose(c, p, atol=1) for c in calls)
    assert not any(c.size == p.size and np.allclose(c, t, atol=1) for c in calls)
    assert (n2 > 0).all()


def _signed_area(w):
    return 0.5 * np.sum(w.real[:-1] * w.imag[1:] - w.real[1:] * w.imag[:-1])


def test_tidal_ellipse_axes_and_sense():
    w = gvpy.ocean.tidal_ellipse(2.0, 0.5, 30.0, 0.0, n=721)
    assert np.abs(w).max() == pytest.approx(2.0, rel=1e-5)
    assert np.abs(w).min() == pytest.approx(0.5, rel=1e-5)
    assert np.rad2deg(np.angle(w[np.argmax(np.abs(w))])) % 180 == pytest.approx(
        30.0, abs=0.5
    )
    assert _signed_area(w) == pytest.approx(np.pi * 2.0 * 0.5, rel=1e-3)
    wcw = gvpy.ocean.tidal_ellipse(2.0, -0.5, 30.0, 0.0, n=721)
    assert _signed_area(wcw) == pytest.approx(-np.pi * 2.0 * 0.5, rel=1e-3)


def test_tidal_ellipse_phase():
    # at phi = 0 the velocity is the major axis rotated back by the phase
    assert gvpy.ocean.tidal_ellipse(1.0, 0.0, 0.0, 90.0, n=5)[0] == pytest.approx(
        0.0, abs=1e-12
    )
    assert gvpy.ocean.tidal_ellipse(1.0, 0.0, 0.0, 0.0, n=5)[0] == pytest.approx(1.0)
