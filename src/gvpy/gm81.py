#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""Garrett & Munk empirical wave spectrum in its 1981 form based on Munk's
chapter in *Evolution of Physical Oceanography* \[[link to
pdf](https://ocw.mit.edu/ans7870/textbooks/Wunsch/Edited/Chapter9.pdf)\].
Variable names follow Munk's notation.

This code was written by Joern Callies. The original code is at
https://github.com/joernc/GM81. I did not modify the code in any way but include
it here for ease of use as the original code does not come as installable
package. I may also be adding some notes. Many thanks to Joern for sharing his code!

See also [notes that come with Jody Klymak's GM Matlab toolbox](http://jklymak.github.io/GarrettMunkMatlab/).

Note on the `K_*` and `P_*` functions: they follow Munk (1981, eq. 9.23a),
where the horizontal velocity spectrum
$F_u(\omega, j) = b^2 N_0 N (\omega^2 + f^2) \omega^{-2} E(\omega, j)$ is the
spectrum of $u^2 + v^2$ and $N^2 F_\zeta$ is the spectrum of $N^2 \zeta^2$.
Despite their names, `K_*` and `P_*` are therefore twice the horizontal kinetic
and the potential energy per unit mass. Their sum is $2 F_e$, with
$F_e = b^2 N_0 N E(\omega, j)$ the energy spectrum. `calc_E_omg` and
`plot_E_omg` return energies (halved) and, in `calc_E_omg`, the $u^2 + v^2$
spectrum as `UV`.
"""

# Copyright (C) 2016 Joern Callies
#
# This file is part of GM81.
#
# GM81 is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# GM81 is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with GM81. If not, see <http://www.gnu.org/licenses/>.

# This module implemets the empirical spectrum of internal waves developed by
# Garrett and Munk, in the incarnation presented in Munk's chapter in Evolution
# of Physical Oceanography, which can be downloaded here:
# http://ocw.mit.edu/resources/res-12-000-evolution-of-physical-oceanography-spring-2007/part-2/wunsch_chapter9.pdf
# The variable names follow Munk's notation.

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import gvpy as gv

E = 6.3e-5
"""Energy parameter $E$ (dimensionless).
"""

js = 3
r"""Mode scale number $j^\star$.
"""

jsum = (np.pi * js / np.tanh(np.pi * js) - 1) / (2 * js**2)
r"""
Sum over a sufficient number of modes such that $j_u \gg j^\star = 3$
$$
\sum_{j=1}^{j_u} (j^2 + j^{\star2})^{-1} = \\frac{\\frac{\pi j^\star}{ \\tanh( \pi j^\star )} -1 }{2 j^{\star2}}
$$
"""

g = 9.81
"""Gravitational acceleration."""


def omg_k_j(k, j, f, N0, b):
    r"""Frequency $\omega$ as a function of horizontal wavenumber $k$ and mode number $j$.

    $$
    \omega = \sqrt{N_0^2 k^2 +f^2(\pi j / b)^2} / (k^2 + (\pi j / b)^2)
    $$
    """
    return np.sqrt(
        (N0**2 * k**2 + f**2 * (np.pi * j / b) ** 2) / (k**2 + (np.pi * j / b) ** 2)
    )


def k_omg_j(omg, j, f, N0, b):
    r"""Horizontal wavenumber as a function of frequency omg and mode number j.

    $$
    k = \sqrt{\\frac{\omega^2 -f^2}{N_0^2 - \omega^2}} \\frac{\pi j}{b}
    $$
    """
    return np.sqrt((omg**2 - f**2) / (N0**2 - omg**2)) * np.pi * j / b


def B(omg, f):
    r"""Munk's $B(\omega)$ describing the frequency distribution.

    $$
    B(\omega) = 2 \pi^{-1} f \omega^{-1} (\omega^2 - f^2)^{-1/2}
    $$
    """
    return 2 / np.pi * f / omg / np.sqrt(omg**2 - f**2)


def H(j):
    # Munk's H(j) describing the mode distribution
    return 1.0 / (j**2 + js**2) / jsum


def E_omg_j(omg, j, f):
    # Munk's E(omg,j)
    return B(omg, f) * H(j) * E


def E_k_j(k, j, f, N, N0, b):
    # Munk's E(omg,j) transformed into hor. wavenumber space:
    # E(k,j) = E(omg,j) domg/dk. The transformation is achieved using the
    # dispersion relation (9.23a) in Munk (1981).
    omg = omg_k_j(k, j, f, N0, b)
    domgdk = (N0**2 - omg**2) / omg * k / (k**2 + (np.pi * j / b) ** 2)
    return E_omg_j(omg, j, f) * domgdk


def P_k_j(k, j, f, N, N0, b):
    # potential energy spectrum (N^2 times displacement spectrum) as a function
    # of hor. wavenumber k and mode number j
    # (gvpy note: spectrum of N^2 zeta^2, twice the potential energy)
    omg = omg_k_j(k, j, f, N0, b)
    return b**2 * N0 * N * (omg**2 - f**2) / omg**2 * E_k_j(k, j, f, N, N0, b)


def K_k_j(k, j, f, N, N0, b):
    # kinetic energy spectrum as a function of hor. wavenumber k and mode
    # number j
    # (gvpy note: spectrum of u^2 + v^2, twice the horizontal kinetic energy)
    omg = omg_k_j(k, j, f, N0, b)
    return b**2 * N0 * N * (omg**2 + f**2) / omg**2 * E_k_j(k, j, f, N, N0, b)


def eta_k_j(k, j, f, N, N0, b):
    # SSH spectrum as a function of hor. wavenumber k and mode number j
    omg = omg_k_j(k, j, f, N0, b)
    return (
        (omg**2 - f**2) ** 2
        / (f**2 * (omg**2 + f**2))
        * K_k_j(k, j, f, N, N0, b)
        / k**2
        * f**2
        / g**2
    )


def P_omg_j(omg, j, f, N, N0, b):
    # potential energy spectrum (N^2 times displacement spectrum) as a function
    # of frequency omg and mode number j
    # (gvpy note: spectrum of N^2 zeta^2, twice the potential energy)
    return b**2 * N0 * N * (omg**2 - f**2) / omg**2 * E_omg_j(omg, j, f)


def K_omg_j(omg, j, f, N, N0, b):
    # kinetic energy spectrum as a function of frequency omg and mode number j
    # (gvpy note: spectrum of u^2 + v^2 [Munk 1981, eq. 9.23a], twice the
    # horizontal kinetic energy)
    return b**2 * N0 * N * (omg**2 + f**2) / omg**2 * E_omg_j(omg, j, f)


def eta_omg_j(omg, j, f, N, N0, b):
    # SSH spectrum as a function of frequency omg and mode number j
    k = k_omg_j(omg, j, f, N0, b)
    return (
        (omg**2 - f**2) ** 2
        / (f**2 * (omg**2 + f**2))
        * K_omg_j(omg, j, f, N, N0, b)
        / k**2
        * f**2
        / g**2
    )


def sqrt_trapz(kh, S):
    # integrate S/sqrt(kh^2-k^2) over all kh, approximating S as piecewise
    # linear but then performing the integration exactly
    a = kh[:-1]
    b = kh[1:]
    A = S[:-1]
    B = S[1:]
    k = kh[0]
    return np.sum(
        (
            (A - B) * (np.sqrt(a**2 - k**2) - np.sqrt(b**2 - k**2))
            + (a * B - b * A)
            * np.log((a + np.sqrt(a**2 - k**2)) / (b + np.sqrt(b**2 - k**2)))
        )
        / (b - a)
    )


def calc_1d(k, S):
    # calculate 1D wavenumber spectrum from 2D isotropic wavenumber spectrum:
    # S1d = 2/pi int_k^infty S2d/sqrt(kh^2-k^2) dkh
    # (The normalization is such that int_0^infty S1d dk = int_0^infty S2d dkh.)
    S1d = np.empty(k.size)
    for i in range(k.size):
        S1d[i] = 2 / np.pi * sqrt_trapz(k[i:], S[i:])
    return S1d


def plot_E_omg(N, lat):
    r"""Plot energy (PE & KE) spectra in frequency space.

    KE is the horizontal kinetic energy $\frac{1}{2}(u^2 + v^2)$ and PE the
    potential energy $\frac{1}{2} N^2 \zeta^2$, half of the `K_omg_j` and
    `P_omg_j` mode sums.

    Parameters
    ----------
    N : float
        Buoyancy frequency at depth.
    lat : float
        Latitude (to determine inertial frequency).

    Returns
    -------
    ax
    omg : np.ndarray
        Frequency (rad/s).
    K_omg, P_omg : np.ndarray
        KE and PE spectral density (m²/s² per rad/s).
    """
    # GM81 is symmetric in f, use |f| so southern latitudes work
    f = np.abs(gv.ocean.inertial_frequency(lat))

    # surface-extrapolated buoyancy frequency
    N0 = 5.2e-3

    # e-folding scale of N(z)
    b = 1.3e3

    # frequency
    omg = np.logspace(np.log10(1.01 * f), np.log10(N), 401)

    # horizontal wavenumber
    k = 2 * np.pi * np.logspace(-6, -2, 401)

    # mode number
    j = np.arange(1, 100)

    # reshape to allow multiplication into 2D array
    Omg = np.reshape(omg, (omg.size, 1))
    K = np.reshape(k, (k.size, 1))
    J = np.reshape(j, (1, j.size))

    # frequency spectra (KE and PE)
    K_omg_j = gv.gm81.K_omg_j(Omg, J, f, N, N0, b)
    P_omg_j = gv.gm81.P_omg_j(Omg, J, f, N, N0, b)

    # wavenumber spectra (KE and PE)
    K_k_j = gv.gm81.K_k_j(K, J, f, N, N0, b)
    P_k_j = gv.gm81.P_k_j(K, J, f, N, N0, b)

    # sum over modes (j refers to modes); K and P are twice the energies
    K_omg = 0.5 * np.sum(K_omg_j, axis=1)
    P_omg = 0.5 * np.sum(P_omg_j, axis=1)
    _K_k = np.sum(K_k_j, axis=1)
    _P_k = np.sum(P_k_j, axis=1)

    # plot frequency spectra
    fig, ax = plt.subplots()
    ax.loglog(omg / (2 * np.pi), 2 * np.pi * K_omg, label="KE")
    ax.loglog(omg / (2 * np.pi), 2 * np.pi * P_omg, label="PE")
    ax.legend(frameon=False)
    ax.set_title("frequency spectra")
    ax.set_xlabel("frequency (cps)")
    ax.set_ylabel("power spectral density (m$^2$/s$^2$/cps)")
    return ax, omg, K_omg, P_omg


def calc_E_omg(N, lat):
    r"""Calculate energy (PE & KE) spectra in frequency space.

    Parameters
    ----------
    N : float
        Buoyancy frequency at depth.
    lat : float
        Latitude (to determine inertial frequency).

    Returns
    -------
    E : xr.Dataset
        Spectral densities per rad/s on `omega` (rad/s):

        - `KE`: horizontal kinetic energy $\frac{1}{2}(u^2 + v^2)$. GM is
          horizontally isotropic, so this is also the spectrum of a single
          velocity component.
        - `PE`: potential energy $\frac{1}{2} N^2 \zeta^2$.
        - `UV`: $u^2 + v^2$, Munk's $F_u$ (twice `KE`), the reference for a
          rotary spectrum summed over both components.

        `KE` + `PE` integrates to the GM energy per unit mass over the
        frequency range.
    """
    # GM81 is symmetric in f, use |f| so southern latitudes work
    f = np.abs(gv.ocean.inertial_frequency(lat))

    # surface-extrapolated buoyancy frequency
    N0 = 5.2e-3

    # e-folding scale of N(z)
    b = 1.3e3

    # frequency
    omg = np.logspace(np.log10(1.01 * f), np.log10(N), 401)

    # horizontal wavenumber
    k = 2 * np.pi * np.logspace(-6, -2, 401)

    # mode number
    j = np.arange(1, 100)

    # reshape to allow multiplication into 2D array
    Omg = np.reshape(omg, (omg.size, 1))
    _K = np.reshape(k, (k.size, 1))
    J = np.reshape(j, (1, j.size))

    # frequency spectra (KE and PE)
    K_omg_j = gv.gm81.K_omg_j(Omg, J, f, N, N0, b)
    P_omg_j = gv.gm81.P_omg_j(Omg, J, f, N, N0, b)

    # sum over modes (j refers to modes)
    # K and P are the spectra of u^2 + v^2 and N^2 zeta^2, twice the energies
    UV_omg = np.sum(K_omg_j, axis=1)
    P_omg = np.sum(P_omg_j, axis=1)

    E = xr.Dataset(
        data_vars=dict(
            KE=(("omega"), 0.5 * UV_omg, {"long_name": "horizontal kinetic energy, (u² + v²)/2"}),
            PE=(("omega"), 0.5 * P_omg, {"long_name": "potential energy, N² ζ²/2"}),
            UV=(("omega"), UV_omg, {"long_name": "horizontal velocity variance, u² + v²"}),
        ),
        coords=dict(omega=(("omega"), omg, {"units": "rad/s"})),
    )

    return E
