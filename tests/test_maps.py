import numpy as np
import pytest
import xarray as xr

import gvpy as gv


def topo():
    return xr.DataArray(
        np.random.default_rng(0).normal(size=(20, 30)),
        coords=dict(lat=np.linspace(10, 11, 20), lon=np.linspace(-5, -3, 30)),
        dims=("lat", "lon"),
    )


def test_add_dist_coords_leaves_input_alone():
    ds = topo().to_dataset(name="z")
    out = gv.maps.add_dist_coords(ds)
    assert "xdist" not in ds.coords
    assert out.xdist.size == 30


def test_hillshade_extent_from_dataarray_coords():
    """Regression test: `"lon" in da` tests data values, so coords were never used."""
    hs = gv.maps.HillShade(topo())
    assert hs.topo_extent == (-5.0, -3.0, 11.0, 10.0)


def test_hillshade_extent_from_numpy_lon_lat():
    """Regression test: numpy lon/lat gave memoryview extents."""
    t = topo()
    hs = gv.maps.HillShade(t.data, lon=t.lon.data, lat=t.lat.data)
    assert hs.topo_extent == (-5.0, -3.0, 11.0, 10.0)


def test_plot_tidal_ellipse_offsets():
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(subplot_kw=dict(projection=ccrs.PlateCarree()))
    # 0.1 m/s eastward at 10 km per m/s is 1 km east of the center
    w = np.array([0.1 + 0j, 0.1j])
    elon, elat = gv.maps.plot_tidal_ellipse(-122.0, 36.0, w, ax, 10)
    plt.close(fig)
    km_per_deg_lat = 6371 * np.pi / 180
    assert elat[0] == 36.0
    assert (elon[0] + 122.0) * km_per_deg_lat * np.cos(np.deg2rad(36.0)) == (
        pytest.approx(1.0)
    )
    assert (elat[1] - 36.0) * km_per_deg_lat == pytest.approx(1.0)
