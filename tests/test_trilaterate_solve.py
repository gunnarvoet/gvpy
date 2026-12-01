import matplotlib

matplotlib.use("Agg")

import gsw  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import xarray as xr  # noqa: E402

from gvpy import trilaterate  # noqa: E402

ANCHOR = (-16.965, 32.5674)
DEPTH = 1900.0


def flat_topo(lon0, lat0, depth=DEPTH):
    return xr.DataArray(
        np.full((21, 21), depth),
        coords=dict(
            lat=np.linspace(lat0 - 0.1, lat0 + 0.1, 21),
            lon=np.linspace(lon0 - 0.12, lon0 + 0.12, 21),
        ),
        dims=("lat", "lon"),
    )


def ship_positions(bearings, radius=1800.0, jitter=0.0, n=1, seed=0):
    """Positions on a circle around the anchor, n per bearing."""
    rng = np.random.default_rng(seed)
    m_lat = gsw.distance([ANCHOR[0]] * 2, [ANCHOR[1], ANCHOR[1] + 1e-3], p=0)[0] / 1e-3
    m_lon = gsw.distance([ANCHOR[0], ANCHOR[0] + 1e-3], [ANCHOR[1]] * 2, p=0)[0] / 1e-3
    out = []
    for b in bearings:
        pts = []
        for _ in range(n):
            e = radius * np.sin(np.deg2rad(b)) + jitter * rng.standard_normal()
            nn = radius * np.cos(np.deg2rad(b)) + jitter * rng.standard_normal()
            pts.append((ANCHOR[0] + e / m_lon, ANCHOR[1] + nn / m_lat))
        out.append(pts)
    return out


def true_hdist(lon, lat):
    return gsw.distance([ANCHOR[0], lon], [ANCHOR[1], lat], p=0)[0]


def distance_m(a, b):
    return gsw.distance([a[0], b[0]], [a[1], b[1]], p=0)[0]


def test_solve_ranges_recovers_anchor_and_bias():
    rng = np.random.default_rng(1)
    pts = [p for group in ship_positions([10, 130, 250], n=5, jitter=20) for p in group]
    lon, lat = np.array(pts).T
    bias = -30.0
    hdist = [true_hdist(lo, la) + bias + rng.normal(0, 1) for lo, la in pts]
    res = trilaterate.solve_ranges(lon, lat, hdist, ANCHOR[0] + 0.001, ANCHOR[1])
    assert distance_m((res.lon, res.lat), ANCHOR) < 3
    assert res.bias == pytest.approx(bias, abs=1.5)
    assert np.isfinite(res.error) and res.error < 3
    assert res.residuals.size == len(pts)


def test_solve_ranges_without_bias_exact():
    pts = [p for group in ship_positions([0, 120, 240]) for p in group]
    lon, lat = np.array(pts).T
    hdist = [true_hdist(lo, la) for lo, la in pts]
    res = trilaterate.solve_ranges(lon, lat, hdist, *ANCHOR, bias=False)
    assert distance_m((res.lon, res.lat), ANCHOR) < 0.1
    assert res.bias == 0.0


def test_solve_ranges_exactly_determined_has_nan_error():
    pts = [p for group in ship_positions([0, 120, 240]) for p in group]
    lon, lat = np.array(pts).T
    hdist = [true_hdist(lo, la) + 5 for lo, la in pts]
    res = trilaterate.solve_ranges(lon, lat, hdist, *ANCHOR)
    assert np.isnan(res.error)
    assert res.bias == pytest.approx(5, abs=0.1)


def test_solve_ranges_too_few():
    with pytest.raises(ValueError):
        trilaterate.solve_ranges([0, 1], [0, 1], [10, 10], 0, 0)


def make_tri(groups, bias=0.0, **kwargs):
    lon0, lat0 = ANCHOR[0] + 0.0005, ANCHOR[1] - 0.0003
    tri = trilaterate.Trilateration(
        "TEST",
        plan_lon=lon0,
        plan_lat=lat0,
        bottom_depth=DEPTH,
        topo=flat_topo(lon0, lat0),
        **kwargs,
    )
    v = tri.vertical_distance
    s = tri.sound_speed_ratio
    for group in groups:
        slant = [np.hypot(true_hdist(lo, la) + bias, v) / s for lo, la in group]
        tri.add_ranges(distances=slant, pos=group)
    return tri


def test_solve_uneven_and_more_points():
    groups = ship_positions([0, 90, 180, 270], n=1)
    groups[0] = ship_positions([0], n=5, jitter=15, seed=3)[0]
    tri = make_tri(groups, bias=-20)
    res = tri.solve()
    assert distance_m((res.lon, res.lat), ANCHOR) < 0.5
    assert res.bias == pytest.approx(-20, abs=0.5)
    assert tri.result is res
    assert res.depth == DEPTH
    assert res.offset > 0


def test_solve_matches_trilaterate_with_one_range_per_point():
    tri = make_tri(ship_positions([20, 140, 260]), bias=-10)
    old, _ = tri.trilaterate(0)
    old_pos = (tri.result.lon, tri.result.lat)
    new = tri.solve()
    assert distance_m(old_pos, (new.lon, new.lat)) < 0.5
    assert new.bias == pytest.approx(old.error, abs=0.5)
    assert not hasattr(tri, "reserr")


def test_geometry_options():
    kwargs = dict(transducer_depth=6.0, release_height=6.0, sound_speed_ratio=1.01)
    tri = make_tri(ship_positions([0, 120, 240]), **kwargs)
    assert tri.vertical_distance == DEPTH - 12
    res = tri.solve()
    assert distance_m((res.lon, res.lat), ANCHOR) < 0.1
    assert abs(res.bias) < 0.1


def test_default_geometry_unchanged():
    p = trilaterate.Point("X", distances=[2500.0, 2600.0], pos=[(0, 0), (0, 0.01)])
    p.horizontal_distance(DEPTH)
    np.testing.assert_allclose(
        p.hdist, np.sqrt(np.array([2500.0, 2600.0]) ** 2 - DEPTH**2)
    )


def test_add_ranges_rejects_times_and_pos():
    tri = make_tri([])
    with pytest.raises(ValueError):
        tri.add_ranges(distances=[2500], times=["2026-01-01"], pos=[(0, 0)])


# cartopy's Geodesic.inverse hands pyproj length-1 arrays when maps.cartopy_scale_bar
# measures the bar, and pyproj converts them to scalars
@pytest.mark.filterwarnings(
    "ignore:Conversion of an array with ndim > 0:DeprecationWarning"
)
def test_plot_results_has_one_axes():
    tri = make_tri(ship_positions([0, 120, 240]))
    tri.solve()
    ax = tri.plot_results(pmlat=0.01)
    assert len(ax.figure.axes) == 1
    plt.close("all")
