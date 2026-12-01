#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Module gvpy.trilaterate for oceanographic mooring trilateration.

Usage
-----
Create a `Trilateration`, add one survey point per `add_ranges` call, then
call `Trilateration.solve`:

```python
tri = gv.trilaterate.Trilateration(
    "M1", plan_lon=lon, plan_lat=lat, bottom_depth=2200, nav=nav, topo=topo
)
tri.add_ranges(times=times1, distances=ranges1)
tri.add_ranges(times=times2, distances=ranges2)
tri.add_ranges(times=times3, distances=ranges3)
tri.solve()
tri.print_result()
```

`Trilateration.solve` is the default solver. It fits position and a common
range bias to all ranges at all points in one least-squares fit, takes any
number of points with any number of ranges each, and reports the bias,
residuals and a position error.

`Trilateration.trilaterate` is kept for backwards compatibility, so results
from earlier notebooks can be reproduced. It uses one range per point,
needs exactly three points, and falls back to the mean of 2-point solutions
that are pulled toward the planned position. Do not use it for new work.
"""

import cartopy.crs as ccrs
import gsw
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import netCDF4  # noqa: F401 (need this to avoid bug in pytest)
import numpy as np
import xarray as xr
from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER
from scipy.optimize import least_squares

import gvpy as gv


class TrilaterationResult:
    "Holds results from triangulation."

    def __init__(self, lon, lat, error, offset=None, bias=None, residuals=None):
        """Generate object holding results from trilateration calculation.

        Parameters
        ----------
        lon : float
            Longitude
        lat : float
            Latitude
        error : float
            Error estimate. From `trifun` (`Trilateration.trilaterate`) this is
            the fitted common range bias in m. From `solve_ranges`
            (`Trilateration.solve`) it is the 1-sigma position uncertainty in
            m.
        offset : float
            Distance to planned location in m
        bias : float, optional
            Fitted common range bias in m, set by `solve_ranges`. See there.
        residuals : array-like, optional
            Range residuals in m, one per sounding, set by `solve_ranges`.
        """

        self.lon = lon
        self.lat = lat
        self.error = error
        self.offset = offset
        self.bias = bias
        self.residuals = None if residuals is None else np.asarray(residuals)

    def __repr__(self):
        offset = "None" if self.offset is None else f"{self.offset:4.1f}"
        return f"TrilaterationResult(lon={self.lon:7.3f}, lat={self.lat:7.3f}, error={self.error:7.3f}, offset={offset})"

    def calculate_offset(self, reflon, reflat):
        """Calculate distance to reference location.

        Parameters
        ----------
        reflon : float
            Reference longitude
        reflat : float
            Reference latitude
        """

        self.offset = gsw.distance(
            np.array([self.lon, reflon]),
            np.array([self.lat, reflat]),
            p=0,
        )[0]


class Range:
    "Represents one trilateration sounding."

    def __init__(self, distance, pos, time=None, sn=None):
        """Generate object holding results from one trilateration sounding.

        Parameters
        ----------
        distance : float
            Ranging result in m.
        pos : tuple or xr.Dataset
            Location information. Either a tuple holding lon/lat of the point,
            or a time series of the ship GPS track.
        time : str or np.datetime64, optional
            Time of the sounding. Needs to be provided if pos is ship track.
        sn : int, optional
            Serial number of the acoustic release.
        """

        self.time = np.datetime64(time, "ns")
        self.distance = distance
        self.sn = sn
        # unpack position information or extract from navigational data
        if isinstance(pos, xr.Dataset):
            self.find_location(pos)
        else:
            # a (lon, lat) pair, also when wrapped in a one-element list
            pos = np.asarray(pos, dtype=float).ravel()
            if pos.size != 2:
                raise ValueError("pos must be one (lon, lat) pair or a ship track")
            self.lon, self.lat = pos

    def find_location(self, pos: xr.Dataset):
        """Find ship location for sounding time in GPS track.

        Parameters
        ----------
        pos : xr.Dataset
            GPS track in xarray.Dataset with data variables lon and lat and
            coordinate time.
        """
        p = pos.interp(time=self.time)
        self.lon = p.lon.data
        self.lat = p.lat.data

    def __str__(self):
        return f"{self.time}  lon: {self.lon:.5f}  lat: {self.lat:.5f}  distance: {self.distance}m"

    def __repr__(self):
        return f"Range(time={self.time}, lon={self.lon:.5f}, lat={self.lat:.5f}, distance={self.distance})"


class Point:
    "Represents one trilateration point that may consist of 1 to N individual soundings."

    def __init__(
        self,
        mooring,
        distances,
        times=None,
        pos=None,
        nav=None,
    ):
        """Create trilateration point. Provide either positions as lon/lat
        tuples, or times of the soundings and the ship's GPS track for position
        information.

        Parameters
        ----------
        mooring : str
            Mooring name
        distances : list or float
            Soundings (signal travel time converted to distance in meters).
        times : list or str or np.datetime64, optional
            Time or times of soundings.
        pos : tuple
            Longitude and latitude of the sounding.
        nav : GPS track information, optional
            Note: Must be provided if pos is None.
        """
        self.mooring = mooring
        self.distances = np.array(distances)
        self.times = times
        self.pos = pos
        self.nav = nav
        self._input_to_ranges()

        self.lon = np.array([r.lon for r in self.ranges])
        self.lat = np.array([r.lat for r in self.ranges])

    def __str__(self):
        return f"mooring: {self.mooring:>6}\nlon: {self.lon}\nlat: {self.lat}\ndistances: {self.distances}"

    def __repr__(self):
        return f"{self.mooring}\n{self.lon}\n{self.lat}\n{self.distances}"

    def horizontal_distance(self, bottom_depth, scale=1.0):
        """Calculate horizontal distance from sounding and bottom depth.

        Parameters
        ----------
        bottom_depth : float
            Vertical distance between transducer and release.
        scale : float, optional
            Factor applied to the slant ranges before the conversion, for
            example a sound speed ratio. Defaults to 1.
        """

        self.hdist = np.sqrt((scale * self.distances) ** 2 - bottom_depth**2)
        self.hdist = np.atleast_1d(self.hdist).ravel()

    def _input_to_ranges(self):
        """Convert input to Point into Ranges."""
        if self.pos is None:
            if self.distances.size == 1:
                self.ranges = [
                    Range(time=self.times, distance=self.distances, pos=self.nav)
                ]
            else:
                self.ranges = [
                    Range(time=ti, distance=di, pos=self.nav)
                    for ti, di in zip(self.times, self.distances)
                ]
        elif self.times is None:
            if self.distances.size == 1:
                self.ranges = [Range(distance=self.distances, pos=self.pos)]
            else:
                self.ranges = [
                    Range(distance=ti, pos=di)
                    for ti, di in zip(self.distances, self.pos)
                ]


class Trilateration:
    def __init__(
        self,
        mooring,
        plan_lon,
        plan_lat,
        bottom_depth=None,
        topo=None,
        nav=None,
        drop_time=None,
        transducer_depth=0.0,
        release_height=0.0,
        sound_speed_ratio=1.0,
    ):
        """Trilaterate one mooring from acoustic ranges to its release.

        Add survey points with `add_ranges`, then solve with `solve` (the
        default). `trilaterate` is kept for backwards compatibility only.

        Parameters
        ----------
        mooring : str
            Mooring name.
        plan_lon, plan_lat : float
            Planned anchor position. Also the solver's initial guess.
        bottom_depth : float, optional
            Water depth at the site in m.
        topo : xr.DataArray, optional
            Bathymetry (positive depth) with `lon` and `lat` coordinates. Smith
            & Sandwell is downloaded if not provided.
        nav : xr.Dataset, optional
            Ship track with `lon` and `lat` along `time`. Needed for ranges
            given as times and for `drop_time`.
        drop_time : str or np.datetime64, optional
            Anchor drop time.
        transducer_depth : float, optional
            Depth of the ranging transducer in m. Defaults to 0.
        release_height : float, optional
            Height of the release above the seafloor in m. Defaults to 0.
        sound_speed_ratio : float, optional
            Mean sound speed over the water column divided by the sound speed
            the deck unit assumed. Slant ranges are multiplied by it.
            Defaults to 1.

        Notes
        -----
        Slant ranges are converted to horizontal ranges with the vertical
        distance `bottom_depth - transducer_depth - release_height`. With the
        defaults this is `bottom_depth`, as in earlier versions.
        """
        self.mooring = mooring
        self.plan_lon = plan_lon
        self.plan_lat = plan_lat
        self.bottom_depth = bottom_depth
        self.transducer_depth = transducer_depth
        self.release_height = release_height
        self.sound_speed_ratio = sound_speed_ratio
        self.points = []
        if topo is None:
            self.add_smith_sandwell()
        else:
            self.topo = topo
        if self.topo is not None:
            self.add_bathy(pmlat=0.05)
        self.nav = nav
        self.drop_time = drop_time

        if drop_time is not None:
            self.drop_time = np.datetime64(drop_time, "ns")
            self.drop_pos = self.nav.interp(time=self.drop_time)
            deltat = slice(self.drop_time - np.timedelta64(20, "m"), self.drop_time)
            self.drop_approach = self.nav.sel(time=deltat)

    @property
    def vertical_distance(self):
        """Vertical distance between transducer and release in m."""
        return self.bottom_depth - self.transducer_depth - self.release_height

    def add_ranges(self, distances, times=None, pos=None):
        """Add one survey point.

        Parameters
        ----------
        distances : float or list
            Slant ranges in m.
        times : str or list, optional
            Times of the ranges. Positions come from `nav`.
        pos : tuple or list of tuples, optional
            Positions (lon, lat) of the ranges. Give either `times` or `pos`.
        """
        if pos is not None and times is not None:
            raise ValueError("give either times or pos, not both")
        if pos is None:
            p = Point(self.mooring, distances=distances, times=times, nav=self.nav)
        else:
            p = Point(self.mooring, distances=distances, pos=pos)
        p.horizontal_distance(self.vertical_distance, scale=self.sound_speed_ratio)
        self.points.append(p)

    def add_smith_sandwell(self):
        print("no bathymetry provided, using Smith & Sandwell")
        toporange = np.array([-0.02, 0.02])
        latrange = self.plan_lat + toporange
        lonscale = np.cos(np.deg2rad(self.plan_lat))
        lonrange = self.plan_lon + toporange / lonscale
        self.topo = gv.ocean.smith_sandwell(lon=lonrange, lat=latrange)

    def plot_locations(self):
        fig, ax = gv.plot.quickfig(fgs=(3, 3))
        ax.plot(self.plan_lon, self.plan_lat, "rx")
        for p in self.points:
            ax.plot(p.lon, p.lat, "k.")
        return ax

    def solve(self, bias=True):
        """Solve for the anchor position with all ranges at all points.

        One least-squares fit over every range of every point, see
        `solve_ranges`. Points may hold different numbers of ranges and there
        may be more than three points. Sets `result`, including `depth` from
        `topo`. Unlike `trilaterate`, there is no fallback to 2-point
        solutions.

        Parameters
        ----------
        bias : bool, optional
            Fit a common range bias. Defaults to True. Needs at least three
            points.

        Returns
        -------
        TrilaterationResult
        """
        if len(self.points) < (3 if bias else 2):
            raise ValueError(f"{len(self.points)} points are too few to solve")
        lon = np.concatenate([np.ravel(p.lon) for p in self.points])
        lat = np.concatenate([np.ravel(p.lat) for p in self.points])
        hdist = np.concatenate([np.ravel(p.hdist) for p in self.points])
        res = solve_ranges(lon, lat, hdist, self.plan_lon, self.plan_lat, bias=bias)
        res.calculate_offset(self.plan_lon, self.plan_lat)
        for attr in ("reserr", "result_3point"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.result = res
        self.add_actual_depth()
        return res

    def trilaterate(self, i=0):
        """Solve with the i-th range of each of exactly three points.

        Kept for backwards compatibility, to reproduce results from earlier
        notebooks. Use `solve` for new work. `solve` uses all ranges and
        avoids the 2-point fallback in `compare_trilateration_solutions`,
        whose 2-point solutions are underdetermined and pulled toward the
        planned position.
        """
        # select i-th sounding at each point
        lon = [p.lon[i] for p in self.points]
        lat = [p.lat[i] for p in self.points]
        hdist = [p.hdist[i] for p in self.points]
        res = trifun(lon, lat, hdist, planlon=self.plan_lon, planlat=self.plan_lat)
        # add offset
        res.calculate_offset(self.plan_lon, self.plan_lat)
        self.result = res
        # find 2 point solutions
        reserr = []
        ind = [[0, 1], [0, 2], [1, 2]]
        for pair in ind:
            lon = [self.points[x].lon[i] for x in pair]
            lat = [self.points[x].lat[i] for x in pair]
            hdist = [self.points[x].hdist[i] for x in pair]
            res2 = trifun(lon, lat, hdist, planlon=self.plan_lon, planlat=self.plan_lat)
            # calculate distances between 2 point solutions and the full 3 point solution
            res2.calculate_offset(res.lon, res.lat)
            reserr.append(res2)
        self.reserr = reserr
        self.compare_trilateration_solutions()
        self.add_actual_depth()
        return res, reserr

    def compare_trilateration_solutions(self):
        lon = [r.lon for r in self.reserr]
        lat = [r.lat for r in self.reserr]
        lonmin = np.min(lon)
        lonmax = np.max(lon)
        latmin = np.min(lat)
        latmax = np.max(lat)
        if self.result.lon > lonmax or self.result.lon < lonmin:
            print("3-point solution longitude outside of 2-point solutions")
            outside = True
        elif self.result.lat > latmax or self.result.lat < latmin:
            print("3-point solution latitude outside of 2-point solutions")
            outside = True
        else:
            outside = False
        if outside:
            self.result_3point = self.result
            dist = gsw.distance(lon, lat, p=0)
            result = TrilaterationResult(
                lon=np.mean(lon), lat=np.mean(lat), error=np.mean(dist)
            )
            result.calculate_offset(self.plan_lon, self.plan_lat)
            self.result = result

    def add_actual_depth(self):
        if self.topo is None:
            self.result.depth = np.nan
            return
        depth = self.topo.interp(lon=self.result.lon, lat=self.result.lat).data
        self.result.depth = np.int32(np.round(depth))

    def add_bathy(self, pmlat=0.02):
        lonscale = np.cos(np.deg2rad(self.plan_lat))
        pmlon = pmlat / lonscale
        mask = (
            (self.topo.lon < self.plan_lon + pmlon)
            & (self.topo.lon > self.plan_lon - pmlon)
            & (self.topo.lat < self.plan_lat + pmlat)
            & (self.topo.lat > self.plan_lat - pmlat)
        )
        b = self.topo.where(mask, drop=True)
        self.b = b

    def plot_map(self):
        projection = ccrs.Mercator()
        cmap = "Blues"
        fig, ax = plt.subplots(
            figsize=(6, 6),
            subplot_kw={"projection": projection},
        )

        mindepth = np.min(self.b)
        maxdepth = np.max(self.b)
        levels = np.arange(mindepth, maxdepth, 20)
        if levels.size < 2:
            # less than 20 m of relief in the map
            levels = np.array([mindepth - 10, mindepth + 10])
        ax.contourf(
            self.b.lon,
            self.b.lat,
            self.b,
            levels,
            cmap=cmap,
            vmin=mindepth,
            vmax=maxdepth + 20,
            extend="both",
            zorder=2,
            transform=ccrs.PlateCarree(),
        )
        gl = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=True,
            linewidth=0.25,
            color="0.2",
            alpha=0.2,
            zorder=30,
        )
        gl.ylocator = mticker.MaxNLocator(3)
        gl.xlocator = mticker.MaxNLocator(3)
        gl.top_labels = False
        gl.right_labels = False
        lon_formatter = LONGITUDE_FORMATTER
        lat_formatter = LATITUDE_FORMATTER
        ax.xaxis.set_major_formatter(lon_formatter)
        ax.yaxis.set_major_formatter(lat_formatter)
        return ax

    def plot_results(self, pmlat=0.005):
        # b = m.add_bathy(topo, pmlonlat=pmlonlat)
        ax = self.plot_map()
        lonscale = np.cos(np.deg2rad(self.plan_lat))
        pmlon = pmlat / lonscale
        topo_extent = (
            self.plan_lon - pmlon,
            self.plan_lon + pmlon,
            self.plan_lat + pmlat,
            self.plan_lat - pmlat,
        )
        ax.set_extent(topo_extent, crs=ccrs.PlateCarree())
        for p in self.points:
            for lon, lat, radius in zip(p.lon, p.lat, p.hdist):
                gv.maps.plot_watch_circle(lon, lat, radius, ax, ec="0.1", alpha=0.3)
        gv.maps.cartopy_scale_bar(ax, (0.2, 0.1), 100, metres_per_unit=1, unit_name="m")
        ax.plot(
            self.plan_lon,
            self.plan_lat,
            transform=ccrs.PlateCarree(),
            color="r",
            marker="o",
        )
        # res, reserr = self.trilaterate(0)
        ax.plot(
            self.result.lon,
            self.result.lat,
            transform=ccrs.PlateCarree(),
            color="w",
            marker="x",
            zorder=60,
        )
        if hasattr(self, "result_3point"):
            ax.plot(
                self.result_3point.lon,
                self.result_3point.lat,
                transform=ccrs.PlateCarree(),
                color="yellow",
                marker="x",
                zorder=60,
            )
        if self.drop_time is not None:
            ax.plot(
                self.drop_approach.lon,
                self.drop_approach.lat,
                transform=ccrs.PlateCarree(),
                color="C5",
            )
            ax.plot(
                self.drop_pos.lon,
                self.drop_pos.lat,
                transform=ccrs.PlateCarree(),
                marker="d",
                color="orange",
            )
        return ax

    def to_netcdf(self):
        if not hasattr(self, "result"):
            self.trilaterate(i=0)
        m = xr.Dataset(
            coords={"mooring": ("mooring", np.array([self.mooring]))},
            data_vars={
                "lon_planned": ("mooring", np.array([self.plan_lon])),
                "lat_planned": ("mooring", np.array([self.plan_lat])),
                "lon_actual": ("mooring", np.array([self.result.lon])),
                "lat_actual": ("mooring", np.array([self.result.lat])),
                "offset": ("mooring", np.array([self.result.offset])),
                "depth_planned": ("mooring", np.array([self.bottom_depth])),
                "depth_actual": ("mooring", np.array([self.result.depth])),
            },
        )
        return m

    def print_result(self):
        if not hasattr(self, "result"):
            self.trilaterate(i=0)
        lonstr, latstr = gv.ocean.lonlatstr(self.result.lon, self.result.lat)
        s = f"{self.mooring:>6}: {latstr}, {lonstr}, {self.result.depth}m"
        print(s)


def trifun(sndlon, sndlat, sndhdist, planlon=None, planlat=None):
    x1, y1, dist_1 = (sndlon[0], sndlat[0], sndhdist[0])
    x2, y2, dist_2 = (sndlon[1], sndlat[1], sndhdist[1])
    if len(sndlon) > 2:
        x3, y3, dist_3 = (sndlon[2], sndlat[2], sndhdist[2])

    # Define a function that evaluates the equations
    def equations(guess):
        x, y, r = guess
        if len(sndlon) > 2:
            return (
                gsw.distance([x, x1], [y, y1], p=0)[0] - (dist_1 - r),
                gsw.distance([x, x2], [y, y2], p=0)[0] - (dist_2 - r),
                gsw.distance([x, x3], [y, y3], p=0)[0] - (dist_3 - r),
            )
        else:
            return (
                gsw.distance([x, x1], [y, y1], p=0)[0] - (dist_1 - r),
                gsw.distance([x, x2], [y, y2], p=0)[0] - (dist_2 - r),
            )

    # Provide an initial guess - the planned location should be pretty good
    if planlon is not None:
        initial_guess = (planlon, planlat, 0)
    else:
        initial_guess = (sndlon.mean(), sndlat.mean(), 10)

    # Find solution
    res = least_squares(equations, initial_guess)

    # Assign results to data structure
    out = TrilaterationResult(lon=res.x[0], lat=res.x[1], error=res.x[2])

    return out


def solve_ranges(lon, lat, hdist, lon0, lat0, bias=True):
    """Least-squares anchor position from horizontal ranges.

    Fits the anchor position, and optionally a range bias common to all
    ranges, to any number of ranges taken from any number of ship positions.
    The unknowns are east and north offsets in m from (`lon0`, `lat0`), which
    is also the initial guess.

    Parameters
    ----------
    lon, lat : array-like
        Ship positions, one per range.
    hdist : array-like
        Horizontal ranges in m.
    lon0, lat0 : float
        Initial guess, typically the planned position.
    bias : bool, optional
        Fit a common range bias. Defaults to True. Needs ranges from at least
        three positions that are not on one line.

    Returns
    -------
    TrilaterationResult
        `lon`, `lat`; `bias` in m, positive when the horizontal ranges are
        longer than the fitted distances; `residuals` in m, fitted distance
        plus bias minus range; `error`, the 1-sigma position uncertainty in m
        from the residual variance and the Jacobian, NaN when there are no
        more ranges than unknowns.

    Notes
    -----
    `error` only reflects scatter between ranges. Errors common to all ranges,
    such as sound speed or the vertical distance used to get horizontal
    ranges, end up in `bias` and in the position, not in `error`.
    """
    lon = np.asarray(lon, dtype=float).ravel()
    lat = np.asarray(lat, dtype=float).ravel()
    hdist = np.asarray(hdist, dtype=float).ravel()
    if not lon.size == lat.size == hdist.size:
        raise ValueError("lon, lat and hdist need the same number of values")
    nparam = 3 if bias else 2
    if hdist.size < nparam:
        raise ValueError(f"{hdist.size} ranges are too few for {nparam} unknowns")

    # meters per degree at the initial guess
    step = 1e-3
    m_lon = gsw.distance([lon0, lon0 + step], [lat0, lat0], p=0)[0] / step
    m_lat = gsw.distance([lon0, lon0], [lat0, lat0 + step], p=0)[0] / step

    def to_lonlat(x):
        return lon0 + x[0] / m_lon, lat0 + x[1] / m_lat

    def residuals(x):
        xlon, xlat = to_lonlat(x)
        d = gsw.distance(
            np.stack([np.full_like(lon, xlon), lon]),
            np.stack([np.full_like(lat, xlat), lat]),
            p=0,
            axis=0,
        )[0]
        r = d - hdist
        return r + x[2] if bias else r

    sol = least_squares(residuals, np.zeros(nparam))
    dof = hdist.size - nparam
    if dof > 0:
        s2 = np.sum(sol.fun**2) / dof
        cov = s2 * np.linalg.pinv(sol.jac.T @ sol.jac)
        error = float(np.sqrt(cov[0, 0] + cov[1, 1]))
    else:
        error = np.nan
    xlon, xlat = to_lonlat(sol.x)
    return TrilaterationResult(
        lon=float(xlon),
        lat=float(xlat),
        error=error,
        bias=float(sol.x[2]) if bias else 0.0,
        residuals=sol.fun,
    )
