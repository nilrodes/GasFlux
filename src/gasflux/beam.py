"""Simrad split-beam pattern, equivalent beam angle and beam geometry.

Beam pattern
------------
With ``x = 2 (theta_al - offset_al) / bw_al`` and ``y`` likewise (``bw`` = full ONE-WAY
-3 dB width), the TWO-WAY compensation is::

    C [dB] = 6.0206 (x^2 + y^2 - 0.18 x^2 y^2),      B = 10^(-C/10) <= 1

At ``x = 1, y = 0`` (half the beamwidth) C = 6.02 dB: the one-way pattern is -3.01 dB
(b = 0.5) and the two-way pattern B = b^2 = 0.25.

The polynomial is a main-lobe fit. The cross term makes it decrease again, and finally
turn negative (B > 1), far off axis. The bracket is therefore never allowed below
``max(x^2, y^2)``. This leaves it unchanged for ``max(|x|, |y|) <= 2.357`` (angles up to
1.18 beamwidths) and only affects directions far outside the main lobe. Side lobes are
not modelled.

Frequency dependence
--------------------
``bw(f) = bw(f_ref) f_ref / f`` and ``psi_db(f) = psi_db(f_ref) + 20 log10(f_ref / f)``.
Angle offsets are held constant. This is the nominal scaling; measured wideband tables
need not follow it, so pass a ``BeamParams`` for the wanted frequency where available.

Angle convention
----------------
``theta_al`` / ``theta_at`` are mechanical split-beam angles from the transducer face
normal. A phase-measuring split beam senses direction cosines, so a direction has
``u = sin(theta_al)``, ``v = sin(theta_at)``, and the angle from the face normal obeys
``sin^2(theta) = sin^2(theta_al) + sin^2(theta_at)``.

Comparison with echopype 0.11.1
-------------------------------
* ``calibrate.calibrate_ek.CalibrateEK80._get_B_theta_phi_m`` uses the same polynomial
  with factor ``0.5 * 6.0206`` (a ONE-WAY value in dB), evaluated at the face normal
  (``x = -offset_al / (bw_al / 2)``), and subtracts it from the BB gain; the factor 2 on
  the gain makes it two-way.
* ``consolidate.add_splitbeam_angle`` returns
  ``electrical_deg / sensitivity - angle_offset`` (linear, no arcsine). Those angles are
  ALREADY referred to the beam axis. This package stores face-normal angles and applies
  the offsets here, so angles from echopype need the offset added back (or must be
  computed with zero offsets); otherwise the offset is subtracted twice. It names the
  first angle ``theta`` (alongship) and the second ``phi`` (athwartship).
* ``beamwidth_twoway_alongship`` / ``..._athwartship`` in the converted EK80 data hold
  Simrad's ``BeamWidthAlongship`` / ``...Athwartship``. Despite the name, the value is
  used (there and here) as the full one-way -3 dB width: only then does the pattern
  integrate to the transducer's two-way equivalent beam angle (see :func:`psi_numeric`).
* For BB data echopype takes beamwidth and offsets from the vendor's wideband table at
  the centre frequency when present (else beamwidth scaled by ``f_nominal / f_c``), and
  scales the equivalent beam angle by ``20 log10(f_nominal / f_c)``, as here.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from gasflux.types import BeamParams

HALF_BEAMWIDTH_TWOWAY_DB = 6.0206
CROSS_TERM = 0.18


def beamwidths(beam: BeamParams, f_hz=None):
    """``(alongship, athwartship)`` one-way -3 dB widths [deg] at ``f_hz``."""
    scale = 1.0 if f_hz is None else beam.f_ref_hz / np.asarray(f_hz, float)
    return beam.beamwidth_al_deg * scale, beam.beamwidth_at_deg * scale


def psi_db(beam: BeamParams, f_hz=None):
    """Equivalent two-way beam angle [dB re 1 sr] at ``f_hz``."""
    if f_hz is None:
        return beam.psi_db
    return (beam.psi_db + 20.0 * np.log10(beam.f_ref_hz / np.asarray(f_hz, float)))[()]


def psi_linear(beam: BeamParams, f_hz=None):
    """Equivalent two-way beam angle [sr] at ``f_hz``."""
    return 10.0 ** (np.asarray(psi_db(beam, f_hz)) / 10.0)[()]


def beam_at(beam: BeamParams, f_hz: float) -> BeamParams:
    """``BeamParams`` scaled to the frequency ``f_hz`` (offsets unchanged)."""
    bw_al, bw_at = beamwidths(beam, f_hz)
    return replace(
        beam,
        beamwidth_al_deg=float(bw_al),
        beamwidth_at_deg=float(bw_at),
        psi_db=float(psi_db(beam, f_hz)),
        f_ref_hz=float(f_hz),
    )


def compensation_db(beam: BeamParams, theta_al_deg, theta_at_deg, f_hz=None):
    """Two-way beam compensation ``-10 log10(B) >= 0`` [dB]. Arguments broadcast."""
    bw_al, bw_at = beamwidths(beam, f_hz)
    x2 = (2.0 * (np.asarray(theta_al_deg, float) - beam.offset_al_deg) / bw_al) ** 2
    y2 = (2.0 * (np.asarray(theta_at_deg, float) - beam.offset_at_deg) / bw_at) ** 2
    bracket = np.maximum(x2 + y2 - CROSS_TERM * x2 * y2, np.maximum(x2, y2))
    return (HALF_BEAMWIDTH_TWOWAY_DB * bracket)[()]


def two_way(beam: BeamParams, theta_al_deg, theta_at_deg, f_hz=None):
    """Two-way beam pattern B, linear power, B = 1 on the beam axis. Arguments broadcast."""
    return 10.0 ** (-np.asarray(compensation_db(beam, theta_al_deg, theta_at_deg, f_hz)) / 10.0)[()]


def psi_numeric(
    beam: BeamParams, f_hz=None, max_x: float = 2.0, n_theta: int = 200, n_phi: int = 360
) -> float:
    """Solid-angle integral of :func:`two_way` [sr], as a cross-check of ``psi_db``.

    Integrates over a cone about the face normal with half angle
    ``max_x`` half-beamwidths (plus the offset). The default, one full beamwidth, is
    where the two-way pattern has fallen by about 24 dB; the fitted polynomial has no
    meaning much further out.
    """
    bw_al, bw_at = (float(v) for v in beamwidths(beam, f_hz))
    limit = max_x * 0.5 * max(bw_al, bw_at) + max(abs(beam.offset_al_deg), abs(beam.offset_at_deg))
    t_max = np.radians(min(limit, 89.9))
    nodes, weights = np.polynomial.legendre.leggauss(n_theta)
    theta = 0.5 * t_max * (nodes + 1.0)
    w_theta = 0.5 * t_max * weights
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    sin_t = np.sin(theta)[:, None]
    al = np.degrees(np.arcsin(sin_t * np.cos(phi)))
    at = np.degrees(np.arcsin(sin_t * np.sin(phi)))
    b = two_way(beam, al, at, f_hz)
    return float(np.sum(w_theta[:, None] * sin_t * b) * 2.0 * np.pi / n_phi)


def off_axis_angle_deg(
    theta_al_deg, theta_at_deg, offset_al_deg: float = 0.0, offset_at_deg: float = 0.0
):
    """Angle of a direction from the axis [deg], combining the two split-beam angles.

    With zero offsets this is the angle from the transducer face normal. With the beam
    offsets it is the angle from the beam axis (offsets subtracted per component, which
    is accurate for offsets of a few degrees or less).
    """
    u = np.sin(np.radians(np.asarray(theta_al_deg, float) - offset_al_deg))
    v = np.sin(np.radians(np.asarray(theta_at_deg, float) - offset_at_deg))
    return np.degrees(np.arcsin(np.minimum(np.hypot(u, v), 1.0)))[()]


def depth_from_range(range_m, theta_al_deg, theta_at_deg, transducer_depth_m: float):
    """Depth below the water surface [m]: ``transducer_depth + range cos(theta)``.

    ``theta`` is the angle from the face normal (no beam offsets); the transducer is
    assumed to face vertically down.
    """
    theta = np.radians(off_axis_angle_deg(theta_al_deg, theta_at_deg))
    return (transducer_depth_m + np.asarray(range_m, float) * np.cos(theta))[()]
