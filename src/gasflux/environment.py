"""Water-column properties from the CTD casts: c(z), alpha(z), rho(z), P(z).

Input
-----
Valeport SWIFT CTD ``*_thinned.csv`` files: one header row, one units row, then
``Date/Time, Depth [m], Pressure [dbar], Temperature [degC], Conductivity [mS/cm],
Salinity [PSU], Sound Velocity [m/s], Density [kg/m^3], Chlorophyll A``.

Quality control (:func:`qc_ctd`)
--------------------------------
1. In-water samples only (finite values, depth > 0, salinity >= 2, -3 < T < 35).
2. Salinity spikes removed: more than 1 PSU away from the 5-sample running median.
   This catches isolated drop-outs and the last sample of several casts (bottom contact).
3. Downcast only (up to the deepest remaining sample) with strictly increasing depth.
4. Cast-level plausibility: liquid sea water cannot be much colder than its freezing
   point (UNESCO 1983). If the median ``T_freeze(S, p) - T`` of a cast exceeds 0.2 K,
   the conductivity-derived salinity is physically implausible (e.g. ice in the
   conductivity cell). :func:`build_environment` then warns
   (:class:`SuspectSalinityWarning`) and marks ``Environment.source``. The measured
   values are NOT replaced unless ``salinity_from`` is given explicitly.

Choices
-------
* Sound speed: Mackenzie (1981), doi:10.1121/1.386920. Validity according to the
  paper's abstract: T -2..30 degC, S 30..40, depth 0..8000 m. Secondary sources
  (NPL technical guide, MathWorks) quote T 2..30 degC and S 25..40.
  :func:`compare_sound_speed` gives the difference to the CTD's own column.
* Absorption: Francois & Garrison (1982), doi:10.1121/1.388673, with pH = 8.0. No pH
  was measured; 8.0 is also the value in the EK80 calibration file. At 40 kHz the only
  pH-dependent term (boric acid) is below 1 % of the total.
* Density: UNESCO EOS-80 in-situ density (UNESCO Tech. Pap. Mar. Sci. 44, 1983),
  computed here so that it stays consistent if the salinity is substituted. ITS-90
  temperatures are converted to IPTS-68. Practical salinity is used as is.
* Pressure: ABSOLUTE, ``P(z) = P_atm + integral_0^z rho g dz`` with standard
  atmosphere and ``constants.G``. ``z`` is the depth below the water surface (the water
  level in the ice hole). Land-fast ice floating in hydrostatic equilibrium displaces
  its own weight of water, so it adds no pressure at a given depth below that level;
  the ice itself must therefore not be added as an extra load. The CTD pressure column
  is not used.
* Below the deepest accepted sample (and above the shallowest one) T and S are held
  constant; the grid extends ``extend_m`` below the deepest sample and the pressure is
  integrated through the extension.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from gasflux.constants import G, P_ATM
from gasflux.paths import data_root
from gasflux.types import Environment

DEFAULT_PH = 8.0
SPIKE_SALINITY_PSU = 1.0
SPIKE_WINDOW = 5
MIN_IN_WATER_SALINITY = 2.0
FREEZING_TOLERANCE_K = 0.2

MACKENZIE_RANGE = {
    "temperature_c": (-2.0, 30.0),
    "salinity_psu": (30.0, 40.0),
    "depth_m": (0.0, 8000.0),
}

_REQUIRED = ("Depth", "Pressure", "Temperature", "Salinity", "Sound Velocity", "Density")


class SuspectSalinityWarning(UserWarning):
    """The cast salinity is incompatible with the measured temperature (below freezing)."""


# --------------------------------------------------------------------------- CTD files


def ctd_file(path: str | Path) -> Path:
    """Resolve a cast to its ``*_thinned.csv`` file.

    ``path`` may be the csv file or the cast directory (e.g. ``CTD/CTD/CTD-05``), absolute
    or relative to DATA_ROOT.
    """
    p = Path(path)
    if not p.exists() and not p.is_absolute():
        p = data_root() / p
    if p.is_dir():
        found = sorted(p.glob("*_thinned.csv"))
        if len(found) != 1:
            raise FileNotFoundError(f"expected one *_thinned.csv in {p}, found {len(found)}")
        p = found[0]
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def load_ctd(path: str | Path) -> pd.DataFrame:
    """Raw CTD samples as a DataFrame (no quality control).

    Column names are those of the file; units are in ``df.attrs["units"]``.
    """
    p = ctd_file(path)
    table = pd.read_csv(p, dtype=str, encoding="utf-8-sig", skipinitialspace=False)
    table.columns = [c.strip() for c in table.columns]
    missing = [c for c in _REQUIRED if c not in table.columns]
    if missing:
        raise ValueError(f"{p}: missing columns {missing}")
    units = {c: str(v).strip() if pd.notna(v) else "" for c, v in table.iloc[0].items()}
    df = table.iloc[1:].reset_index(drop=True)
    for col in df.columns:
        if col == "Date/Time":
            df[col] = pd.to_datetime(df[col], format="%Y/%m/%d %H:%M:%S.%f")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df.attrs["units"] = units
    df.attrs["source"] = str(p)
    return df


def qc_ctd(df: pd.DataFrame) -> pd.DataFrame:
    """Accepted downcast samples on a strictly increasing depth (see module docstring).

    ``attrs`` of the result: ``n_raw``, ``n_not_in_water``, ``n_spike``,
    ``n_not_downcast``, ``supercooling_k`` (median ``T_freeze - T``) and
    ``salinity_suspect``.
    """
    n_raw = len(df)
    d = df.reset_index(drop=True)
    wet = (
        np.isfinite(d[["Depth", "Temperature", "Salinity"]].to_numpy(float)).all(axis=1)
        & (d["Depth"] > 0)
        & (d["Salinity"] >= MIN_IN_WATER_SALINITY)
        & d["Temperature"].between(-3.0, 35.0)
    )
    d = d[wet].reset_index(drop=True)
    n_dry = n_raw - len(d)

    median = d["Salinity"].rolling(SPIKE_WINDOW, center=True, min_periods=1).median()
    good = (d["Salinity"] - median).abs() <= SPIKE_SALINITY_PSU
    n_spike = int((~good).sum())
    d = d[good].reset_index(drop=True)
    if len(d) < 2:
        raise ValueError("fewer than two usable CTD samples")

    n_before = len(d)
    d = d.iloc[: int(d["Depth"].to_numpy().argmax()) + 1]
    depth = d["Depth"].to_numpy(float)
    previous_max = np.concatenate([[-np.inf], np.maximum.accumulate(depth)[:-1]])
    d = d[depth > previous_max].reset_index(drop=True)

    p_dbar = d["Depth"].to_numpy(float) * 1.01  # adequate for the freezing point
    supercooling = float(
        np.median(freezing_point(d["Salinity"].to_numpy(float), p_dbar) - d["Temperature"])
    )
    d.attrs = dict(df.attrs)
    d.attrs.update(
        n_raw=n_raw,
        n_not_in_water=int(n_dry),
        n_spike=n_spike,
        n_not_downcast=int(n_before - len(d)),
        supercooling_k=supercooling,
        salinity_suspect=bool(supercooling > FREEZING_TOLERANCE_K),
    )
    return d


# ---------------------------------------------------------------------------- physics


def mackenzie(T, S, D):
    """Sound speed [m/s], Mackenzie (1981). T [degC], S [PSU], D = depth [m]."""
    T, S, D = (np.asarray(v, float) for v in (T, S, D))
    c = (
        1448.96
        + 4.591 * T
        - 5.304e-2 * T**2
        + 2.374e-4 * T**3
        + 1.340 * (S - 35.0)
        + 1.630e-2 * D
        + 1.675e-7 * D**2
        - 1.025e-2 * T * (S - 35.0)
        - 7.139e-13 * T * D**3
    )
    return c[()]


def mackenzie_in_range(T, S, D):
    """True where (T, S, D) lie inside the validity range of the 1981 paper."""
    ok = True
    for value, key in zip((T, S, D), ("temperature_c", "salinity_psu", "depth_m"), strict=True):
        lo, hi = MACKENZIE_RANGE[key]
        v = np.asarray(value, float)
        ok = ok & (v >= lo) & (v <= hi)
    return np.asarray(ok)[()]


def francois_garrison(f_hz, T, S, depth_m, c=None, pH=DEFAULT_PH):
    """Sea-water sound absorption [dB/m], Francois & Garrison (1982).

    Parameters: frequency [Hz], T [degC], S [PSU], depth [m], sound speed ``c`` [m/s]
    (``None``: the paper's approximation ``1412 + 3.21 T + 1.19 S + 0.0167 D``) and pH.
    Arguments broadcast. The paper's formula gives dB/km with frequency in kHz.
    """
    f = np.asarray(f_hz, float) / 1000.0
    T, S, D = (np.asarray(v, float) for v in (T, S, depth_m))
    if c is None:
        c = 1412.0 + 3.21 * T + 1.19 * S + 0.0167 * D
    c = np.asarray(c, float)
    theta = 273.0 + T  # as in the paper

    # boric acid
    a1 = 8.86 / c * 10.0 ** (0.78 * pH - 5.0)
    f1 = 2.8 * np.sqrt(S / 35.0) * 10.0 ** (4.0 - 1245.0 / theta)
    boric = a1 * f1 * f**2 / (f1**2 + f**2)
    # magnesium sulphate
    a2 = 21.44 * S / c * (1.0 + 0.025 * T)
    p2 = 1.0 - 1.37e-4 * D + 6.2e-9 * D**2
    f2 = 8.17 * 10.0 ** (8.0 - 1990.0 / theta) / (1.0 + 0.0018 * (S - 35.0))
    mgso4 = a2 * p2 * f2 * f**2 / (f2**2 + f**2)
    # pure water
    a3 = np.where(
        T <= 20.0,
        4.937e-4 - 2.59e-5 * T + 9.11e-7 * T**2 - 1.50e-8 * T**3,
        3.964e-4 - 1.146e-5 * T + 1.45e-7 * T**2 - 6.5e-10 * T**3,
    )
    p3 = 1.0 - 3.83e-5 * D + 4.9e-10 * D**2
    water = a3 * p3 * f**2
    return ((boric + mgso4 + water) / 1000.0)[()]


def density_eos80(S, T, p_dbar=0.0):
    """In-situ density [kg/m^3], UNESCO EOS-80.

    S practical salinity, T [degC, ITS-90], ``p_dbar`` gauge pressure [dbar].
    """
    S = np.asarray(S, float)
    t = 1.00024 * np.asarray(T, float)  # IPTS-68
    p = np.asarray(p_dbar, float) / 10.0  # bar
    s15 = S**1.5
    rho_w = (
        999.842594 + 6.793952e-2 * t - 9.095290e-3 * t**2 + 1.001685e-4 * t**3
        - 1.120083e-6 * t**4 + 6.536332e-9 * t**5
    )
    rho0 = (
        rho_w
        + (8.24493e-1 - 4.0899e-3 * t + 7.6438e-5 * t**2 - 8.2467e-7 * t**3 + 5.3875e-9 * t**4) * S
        + (-5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * t**2) * s15
        + 4.8314e-4 * S**2
    )
    k0 = (
        19652.21 + 148.4206 * t - 2.327105 * t**2 + 1.360477e-2 * t**3 - 5.155288e-5 * t**4
        + (54.6746 - 0.603459 * t + 1.09987e-2 * t**2 - 6.1670e-5 * t**3) * S
        + (7.944e-2 + 1.6483e-2 * t - 5.3009e-4 * t**2) * s15
    )
    a = (
        3.239908 + 1.43713e-3 * t + 1.16092e-4 * t**2 - 5.77905e-7 * t**3
        + (2.2838e-3 - 1.0981e-5 * t - 1.6078e-6 * t**2) * S
        + 1.91075e-4 * s15
    )
    b = (
        8.50935e-5 - 6.12293e-6 * t + 5.2787e-8 * t**2
        + (-9.9348e-7 + 2.0816e-8 * t + 9.1697e-10 * t**2) * S
    )
    return (rho0 / (1.0 - p / (k0 + a * p + b * p**2)))[()]


def freezing_point(S, p_dbar=0.0):
    """Freezing temperature of sea water [degC], UNESCO (1983)."""
    S = np.asarray(S, float)
    p = np.asarray(p_dbar, float)
    return (-0.0575 * S + 1.710523e-3 * S**1.5 - 2.154996e-4 * S**2 - 7.53e-4 * p)[()]


def hydrostatic_pressure(depth_m, temperature_c, salinity_psu, p_atm_pa=P_ATM, n_iter=4):
    """Absolute pressure [Pa] and EOS-80 density on a depth grid that starts at 0.

    ``P = p_atm + integral rho g dz`` (trapezoidal rule); density and pressure are
    iterated because the density depends weakly on pressure.
    """
    z = np.asarray(depth_m, float)
    if z[0] != 0.0 or np.any(np.diff(z) <= 0):
        raise ValueError("depth grid must start at 0 and increase strictly")
    gauge = 1027.0 * G * z
    for _ in range(n_iter):
        rho = density_eos80(salinity_psu, temperature_c, gauge / 1.0e4)
        step = 0.5 * (rho[1:] + rho[:-1]) * G * np.diff(z)
        gauge = np.concatenate([[0.0], np.cumsum(step)])
    rho = density_eos80(salinity_psu, temperature_c, gauge / 1.0e4)
    return p_atm_pa + gauge, rho


# ------------------------------------------------------------------------ environment


def build_environment(
    path: str | Path,
    f_ref_hz: float = 40000.0,
    *,
    pH: float = DEFAULT_PH,
    salinity_from: str | Path | None = None,
    dz_m: float = 0.1,
    extend_m: float = 5.0,
    p_atm_pa: float = P_ATM,
) -> Environment:
    """Profile of one cast on a uniform depth grid from the surface (0 m).

    ``salinity_from`` names another cast whose (quality-controlled) salinity profile
    replaces the salinity of this one, e.g. when this cast is flagged as suspect.
    """
    cast = qc_ctd(load_ctd(path))
    z_s = cast["Depth"].to_numpy(float)
    z_max = float(z_s[-1])
    n = int(np.ceil((z_max + extend_m) / dz_m - 1e-9))
    z = np.arange(n + 1) * dz_m
    temperature = np.interp(z, z_s, cast["Temperature"].to_numpy(float))

    note = (
        f"{cast.attrs['source']} | QC kept {len(cast)}/{cast.attrs['n_raw']} samples, "
        f"measured {z_s[0]:.2f}-{z_max:.2f} m (T, S held outside) | pH={pH:g}"
    )
    if salinity_from is None:
        salinity = np.interp(z, z_s, cast["Salinity"].to_numpy(float))
        if cast.attrs["salinity_suspect"]:
            message = (
                f"SUSPECT salinity: water is {cast.attrs['supercooling_k']:.2f} K below the "
                "freezing point of the measured salinity (conductivity fault?)"
            )
            warnings.warn(f"{cast.attrs['source']}: {message}", SuspectSalinityWarning,
                          stacklevel=2)
            note += f" | {message}"
    else:
        donor = qc_ctd(load_ctd(salinity_from))
        if donor.attrs["salinity_suspect"]:
            raise ValueError(f"salinity donor {donor.attrs['source']} is itself suspect")
        salinity = np.interp(
            z, donor["Depth"].to_numpy(float), donor["Salinity"].to_numpy(float)
        )
        note += f" | salinity SUBSTITUTED from {donor.attrs['source']}"

    pressure, density = hydrostatic_pressure(z, temperature, salinity, p_atm_pa)
    c = mackenzie(temperature, salinity, z)
    alpha = francois_garrison(f_ref_hz, temperature, salinity, z, c, pH)
    return Environment(
        depth_m=z,
        temperature_c=temperature,
        salinity_psu=salinity,
        sound_speed=c,
        density=density,
        pressure_pa=pressure,
        absorption_db_m=alpha,
        f_ref_hz=float(f_ref_hz),
        source=note,
    )


def absorption_at(env: Environment, f_hz, depth_m, pH: float = DEFAULT_PH):
    """Francois-Garrison absorption [dB/m] at any frequency from the profile of ``env``.

    ``f_hz`` and ``depth_m`` broadcast against each other.
    """
    return francois_garrison(
        f_hz,
        env.at("temperature_c", depth_m),
        env.at("salinity_psu", depth_m),
        depth_m,
        env.at("sound_speed", depth_m),
        pH,
    )


def path_means(env: Environment, depth_top_m: float, depth_bottom_m: float):
    """Path-mean sound speed [m/s] and absorption [dB/m] over a depth interval.

    Sound speed is the harmonic mean ``dz / integral(dz / c)`` (it preserves the travel
    time); absorption is the arithmetic mean ``integral(alpha dz) / dz`` (it preserves
    the total loss). Equal limits return the point values. For an echo sounder use
    ``depth_top_m = transducer depth``.
    """
    lo, hi = sorted((float(depth_top_m), float(depth_bottom_m)))
    if hi - lo < 1e-9:
        return float(env.at("sound_speed", lo)), float(env.at("absorption_db_m", lo))
    inner = env.depth_m[(env.depth_m > lo) & (env.depth_m < hi)]
    z = np.unique(np.concatenate([np.linspace(lo, hi, 201), inner]))
    c = env.at("sound_speed", z)
    alpha = env.at("absorption_db_m", z)
    c_h = (hi - lo) / np.trapezoid(1.0 / c, z)
    return float(c_h), float(np.trapezoid(alpha, z) / (hi - lo))


def compare_sound_speed(cast: pd.DataFrame) -> dict:
    """Mackenzie minus the CTD 'Sound Velocity' column for the samples of ``cast``.

    The CTD column is derived from the same T, S and pressure, so this compares the two
    equations; it cannot reveal a sensor fault.
    """
    own = mackenzie(
        cast["Temperature"].to_numpy(float),
        cast["Salinity"].to_numpy(float),
        cast["Depth"].to_numpy(float),
    )
    diff = np.atleast_1d(own) - cast["Sound Velocity"].to_numpy(float)
    inside = mackenzie_in_range(cast["Temperature"], cast["Salinity"], cast["Depth"])
    return {
        "mean_diff_m_s": float(diff.mean()),
        "max_abs_diff_m_s": float(np.abs(diff).max()),
        "fraction_in_valid_range": float(np.mean(inside)),
        "n": int(len(diff)),
    }
