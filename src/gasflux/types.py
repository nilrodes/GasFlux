"""Interfaces shared by all gasflux modules (frozen in Phase 0).

Conventions
-----------
* SI units everywhere: m, s, Pa, K, kg, mol, Hz. Absorption is dB/m. Angles are in degrees.
* ``range_m``  : slant range from the transducer face.
* ``depth_m``  : depth below the water surface, positive down
  (``depth = transducer_depth + range * cos(theta)``).
* ``theta_al`` / ``theta_at`` : mechanical split-beam angles alongship / athwartship,
  measured from the transducer face normal. Angle offsets are applied only inside the beam
  pattern, never to the stored angles.
* ``B``        : TWO-WAY beam pattern, linear power, relative to the beam axis (B = 1 on axis,
  B = b**2 with b the one-way power pattern). At half the one-way -3 dB beamwidth, B = 0.25.
  "Beam compensation in dB" is always two-way: ``-10*log10(B) >= 0``.
* ``Sv``       : dB re 1 m^-1. ``s_v = 10**(Sv/10)``. Equivalent beam angle Psi = integral of B
  over solid angle, so that ``s_v * Psi * r**2 * dr = sum_i sigma_bs_i * B_i`` for a range shell.
* ``TS``       : dB re 1 m^2 = ``10*log10(sigma_bs)``; sigma_bs is the differential backscattering
  cross-section (NOT the 4*pi spherical one).
* ``a_eq``     : radius of the sphere with the same volume as the bubble.
* ``chi``      : aspect ratio, major/minor axis of the oblate spheroid (>= 1).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

FloatArray = np.ndarray


@dataclass(frozen=True)
class BeamParams:
    """Transducer beam at the band centre frequency ``f_ref_hz``."""

    beamwidth_al_deg: float  # full one-way -3 dB width, alongship
    beamwidth_at_deg: float  # full one-way -3 dB width, athwartship
    offset_al_deg: float
    offset_at_deg: float
    psi_db: float  # equivalent two-way beam angle, dB re 1 sr, at f_ref_hz
    f_ref_hz: float


@dataclass
class Echogram:
    """Calibrated, pulse-compressed data of one station (one channel).

    Two-dimensional arrays are ``[n_ping, n_range]``. ``range_m`` is uniformly spaced.
    """

    station: str
    ping_time: np.ndarray  # datetime64[ns], [n_ping]
    range_m: FloatArray  # [n_range]
    sv_db: FloatArray  # calibrated Sv
    ts_db: FloatArray  # point-scattering strength, NOT beam compensated
    theta_al_deg: FloatArray
    theta_at_deg: FloatArray
    beam: BeamParams
    transducer_depth_m: float
    sound_speed: float  # m/s, value used in the calibration
    absorption_db_m: float  # value used in the calibration, at beam.f_ref_hz
    f_start_hz: float
    f_stop_hz: float
    pulse_length_s: float  # transmitted pulse duration
    tau_compressed_s: float  # effective duration of the compressed pulse
    tx_power_w: float
    meta: dict = field(default_factory=dict)

    @property
    def dr(self) -> float:
        return float(self.range_m[1] - self.range_m[0])


@dataclass
class Environment:
    """Water-column profile from one CTD cast, on an increasing depth grid."""

    depth_m: FloatArray
    temperature_c: FloatArray
    salinity_psu: FloatArray
    sound_speed: FloatArray  # m/s
    density: FloatArray  # kg/m^3
    pressure_pa: FloatArray  # ABSOLUTE pressure (atmosphere + water column)
    absorption_db_m: FloatArray  # at f_ref_hz
    f_ref_hz: float
    source: str = ""

    def at(self, name: str, depth_m) -> FloatArray:
        """Linear interpolation of a profile variable at ``depth_m`` (end values held)."""
        return np.interp(depth_m, self.depth_m, getattr(self, name))


@dataclass(frozen=True)
class LayerGrid:
    """Depth layers defined in range from the transducer."""

    edges_m: FloatArray  # [n_layer + 1], increasing

    @property
    def centres_m(self) -> FloatArray:
        return 0.5 * (self.edges_m[:-1] + self.edges_m[1:])

    @property
    def thickness_m(self) -> FloatArray:
        return np.diff(self.edges_m)

    @property
    def n(self) -> int:
        return len(self.edges_m) - 1


@dataclass
class StreamAxis:
    """Position of the single bubble stream, per ping and layer ``[n_ping, n_layer]``."""

    layers: LayerGrid
    theta_al_deg: FloatArray
    theta_at_deg: FloatArray
    n_samples: np.ndarray  # number of angle samples that went into each estimate
    valid: np.ndarray  # bool; False where no reliable estimate exists


@dataclass
class TargetSet:
    """Accepted single targets; every array is ``[n_target]``."""

    station: str
    ping_index: np.ndarray
    range_m: FloatArray
    depth_m: FloatArray
    ts_uncomp_db: FloatArray
    theta_al_deg: FloatArray
    theta_at_deg: FloatArray
    compensation_db: FloatArray  # two-way, >= 0
    ts_db: FloatArray  # compensated: ts_uncomp_db + compensation_db
    echo_length_ratio: FloatArray  # echo length / nominal compressed pulse
    angle_sd_deg: FloatArray
    freq_hz: FloatArray | None = None  # [n_freq]
    ts_f_db: FloatArray | None = None  # [n_target, n_freq], compensated

    def __len__(self) -> int:
        return len(self.range_m)


@dataclass
class SizeModel:
    """Band- and tilt-averaged sigma_bs of one bubble, tabulated against radius and depth."""

    a_eq_m: FloatArray  # [n_a], increasing
    depth_m: FloatArray  # [n_depth], increasing
    sigma_bs_m2: FloatArray  # [n_depth, n_a]
    chi: FloatArray  # [n_depth, n_a], aspect ratio used
    label: str
    # sigma_bs[m^2] -> a_eq[m] at one depth; set by gasflux.scattering (handles non-monotonicity)
    inverter: Callable[[FloatArray, float], FloatArray] | None = None

    def sigma_bs(self, a_eq_m, depth_m: float) -> FloatArray:
        at_depth = np.array([np.interp(depth_m, self.depth_m, col) for col in self.sigma_bs_m2.T])
        return np.interp(a_eq_m, self.a_eq_m, at_depth, left=np.nan, right=np.nan)

    def radius(self, sigma_bs_m2, depth_m: float) -> FloatArray:
        if self.inverter is None:
            raise ValueError("SizeModel has no inverter")
        return self.inverter(np.asarray(sigma_bs_m2, float), depth_m)


@dataclass
class LayerSizeStats:
    """Number-weighted size statistics of single targets in each layer."""

    layers: LayerGrid
    n_targets: np.ndarray  # [n_layer]
    mean_volume_m3: FloatArray  # <V>, in situ, [n_layer]
    mean_sigma_bs_m2: FloatArray  # <sigma_bs>, [n_layer]
    a_eq_m: list[FloatArray]  # radii per layer
    sigma_bs_m2: list[FloatArray]  # matching compensated cross-sections per layer

    @property
    def volume_per_sigma_m(self) -> FloatArray:
        return self.mean_volume_m3 / self.mean_sigma_bs_m2


@dataclass
class FluxResult:
    """Gas flow per ping and layer ``[n_ping, n_layer]``; NaN where a layer is invalid."""

    station: str
    ping_time: np.ndarray
    layers: LayerGrid
    sigma_sum_m2: FloatArray  # beam-corrected total sigma_bs in each layer
    q_layer_m3_s: FloatArray  # volume flow at the pressure/temperature of the layer
    n_flow_mol_s: FloatArray  # molar flow
    q_seabed_m3_s: FloatArray  # same moles at seabed pressure/temperature
    q_stp_m3_s: FloatArray  # same moles at 273.15 K, 101325 Pa
    valid: np.ndarray
    meta: dict = field(default_factory=dict)
