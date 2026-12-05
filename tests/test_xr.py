import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

import gvpy as gv  # noqa: F401  (registers the .gv accessor)


def time_series(sampling_period_s, n=100, start="2025-01-01"):
    """Regularly sampled time series with the given sampling period."""
    time = np.datetime64(start) + (
        np.arange(n) * np.timedelta64(round(sampling_period_s * 1e9), "ns")
    )
    return xr.DataArray(np.arange(n, dtype=float), coords=dict(time=time))


@pytest.mark.parametrize(
    "sampling_period_s",
    [0.0625, 0.5, 1.0, 2.0, 60.0, 600.0],
)
def test_sampling_period_recovers_sampling_period(sampling_period_s):
    """The sampling period is recovered for sub-second and multi-second rates."""
    da = time_series(sampling_period_s)
    assert da.gv.sampling_period == pytest.approx(sampling_period_s)


def test_sampling_period_returns_float():
    """Sub-second sampling must not be truncated to an integer number of seconds."""
    da = time_series(0.5)
    assert isinstance(da.gv.sampling_period, float)


def test_sampling_period_rounds_away_jitter():
    """Timestamp jitter well below the sampling period is rounded away."""
    da = time_series(0.5)
    rng = np.random.default_rng(42)
    jitter = rng.integers(-2000, 2000, size=da.time.size) * np.timedelta64(1, "ns")
    da = da.assign_coords(time=da.time + jitter)
    assert da.gv.sampling_period == 0.5


def test_sampling_period_without_time_dimension_is_none():
    """Without a time dimension there is no sampling period to report."""
    da = xr.DataArray(np.arange(10.0), coords=dict(depth=np.arange(10.0)))
    assert da.gv.sampling_period is None


@pytest.mark.parametrize("sampling_period_s", [0.5, 2.0])
def test_ts_lp_runs_for_sub_second_sampling(sampling_period_s):
    """Filtering derives the sampling frequency from the sampling period."""
    da = time_series(sampling_period_s, n=500)
    out = da.gv.ts_lp(cutoff_period=20 * sampling_period_s)
    assert np.isfinite(out).all()


@pytest.fixture
def spectrum_series():
    """Time series long enough to compute a spectrum from."""
    da = time_series(0.5, n=2000)
    yield da
    plt.close("all")


def secondary_axis_labels(ax):
    """Tick labels of the secondary frequency axis drawn by plot_spectrum."""
    return [
        label.get_text().strip()
        for child in ax.child_axes
        for label in child.get_xticklabels()
    ]


def test_plot_spectrum_without_latitude_runs(spectrum_series):
    """A spectrum can be plotted for data that carries no latitude."""
    ax = spectrum_series.gv.plot_spectrum(show_gm=False)
    assert ax.lines


def test_plot_spectrum_without_latitude_omits_inertial_frequency(spectrum_series):
    """Without a latitude the inertial frequency cannot be marked."""
    ax = spectrum_series.gv.plot_spectrum(show_gm=False)
    assert "f" not in secondary_axis_labels(ax)


def test_plot_spectrum_with_latitude_marks_inertial_frequency(spectrum_series):
    """Given a latitude, the inertial frequency is marked."""
    ax = spectrum_series.gv.plot_spectrum(lat=32.0, show_gm=False)
    assert "f" in secondary_axis_labels(ax)


def test_plot_spectrum_uses_latitude_attribute(spectrum_series):
    """A lat attribute is used when no latitude is passed."""
    da = spectrum_series.assign_attrs(lat=32.0)
    ax = da.gv.plot_spectrum(show_gm=False)
    assert "f" in secondary_axis_labels(ax)


def test_plot_spectrum_show_gm_without_latitude_raises(spectrum_series):
    """The GM spectrum needs a latitude and says so."""
    with pytest.raises(ValueError, match="latitude"):
        spectrum_series.gv.plot_spectrum(show_gm=True, N=2e-3)


def test_tplot_does_not_change_input_units():
    """Regression test: tplot rewrote the caller's units attribute in place."""
    da = time_series(60.0)
    da.attrs["units"] = "m s-1"
    da.gv.tplot()
    assert da.attrs["units"] == "m s-1"


def test_zplot_grid_false():
    """Regression test: grid was popped twice, so grid=False still drew a grid."""
    da = xr.DataArray(np.arange(5.0), coords=dict(depth=np.arange(5.0)))
    ax = da.gv.zplot(grid=False)
    assert not any(line.get_visible() for line in ax.get_xgridlines())


def test_dataset_accessor_on_gridded_dataset():
    """Regression test: ds.gv raised for 1-D lat/lon dimension coordinates."""
    ds = xr.Dataset(
        dict(z=(("lat", "lon"), np.zeros((3, 4)))),
        coords=dict(lat=np.arange(3.0), lon=np.arange(4.0)),
    )
    ds.gv
    assert "dist" not in ds.coords


def test_dataset_accessor_adds_dist_for_track():
    time = np.datetime64("2025-01-01") + np.arange(3) * np.timedelta64(1, "h")
    ds = xr.Dataset(
        coords=dict(time=time, lon=("time", [0.0, 0.1, 0.2]), lat=("time", [0.0] * 3))
    )
    ds.gv
    assert ds.dist.dims == ("time",)
    assert ds.dist[0] == 0 and ds.dist[-1] > 0


def test_plot_spectrum_is_density_per_cpd():
    """The area under the plotted spectrum on the cpd axis equals the variance.

    Regression test: the spectrum was plotted per rad/s while labelled per cpd,
    about 86400 / 2 pi times too large.
    """
    rng = np.random.default_rng(0)
    time = np.datetime64("2025-01-01") + np.arange(4096) * np.timedelta64(1, "h")
    da = xr.DataArray(rng.normal(size=time.size), coords=dict(time=time))
    ax = da.gv.plot_spectrum(nwind=1, show_gm=False)
    line = ax.get_lines()[-1]
    f_cpd, S = line.get_xdata(), line.get_ydata()
    assert f_cpd[-1] == pytest.approx(12.0)  # Nyquist for hourly data
    np.testing.assert_allclose(np.sum(S) * (f_cpd[1] - f_cpd[0]), da.var(), rtol=0.05)


def test_plot_spectrum_gm_is_density_per_cpd():
    """The GM81 curve is converted to per cpd the same way."""
    time = np.datetime64("2025-01-01") + np.arange(1024) * np.timedelta64(1, "h")
    da = xr.DataArray(
        np.random.default_rng(1).normal(size=time.size), coords=dict(time=time)
    )
    ax = da.gv.plot_spectrum(lat=30.0, N=2e-3)
    gm = next(line for line in ax.get_lines() if line.get_label() == "GM81")
    E = gv.gm81.calc_E_omg(N=2e-3, lat=30.0)
    np.testing.assert_allclose(
        np.trapezoid(gm.get_ydata(), gm.get_xdata()),
        np.trapezoid(E.KE, E.omega),
        rtol=1e-6,
    )


def hourly_noise(scale, seed=0):
    time = np.datetime64("2025-01-01") + np.arange(1024) * np.timedelta64(1, "h")
    rng = np.random.default_rng(seed)
    return xr.DataArray(scale * rng.normal(size=time.size), coords=dict(time=time))


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e3])
def test_plot_spectrum_ylim_follows_data(scale):
    """The y-limits frame the spectrum for any variance."""
    ax = hourly_noise(scale).gv.plot_spectrum(show_gm=False)
    S = ax.get_lines()[-1].get_ydata()
    ymin, ymax = ax.get_ylim()
    assert ymin <= S.min() and S.max() <= ymax
    # no more than one decade of empty space on either side
    assert S.min() / ymin < 10 and ymax / S.max() < 10


def test_plot_spectrum_ylim_grows_with_overlay():
    ax = hourly_noise(1.0).gv.plot_spectrum(show_gm=False)
    ax = hourly_noise(1e3, seed=1).gv.plot_spectrum(ax=ax, show_gm=False)
    assert ax.get_lines()[-1].get_ydata().max() <= ax.get_ylim()[1]


def test_plot_spectrum_overlay_keeps_ylim_set_by_caller():
    ax = hourly_noise(1.0).gv.plot_spectrum(show_gm=False)
    ax.set(ylim=(1e-6, 1e-1))
    ax = hourly_noise(1e3, seed=1).gv.plot_spectrum(ax=ax, show_gm=False)
    assert ax.get_ylim() == pytest.approx((1e-6, 1e-1))


def test_plot_spectrum_slope_guides_follow_spectrum():
    """The guides sit at the spectrum level, so they scale with the data."""
    ylims = []
    for scale in [1.0, 1e3]:
        ax = hourly_noise(scale).gv.plot_spectrum(lat=30.0, N=2e-3)
        guides = [line for line in ax.get_lines() if line.get_color() == "C6"]
        assert len(guides) == 2
        ylims.append(guides[0].get_ydata()[0])
    assert ylims[1] / ylims[0] == pytest.approx(1e6)
