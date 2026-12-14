"""EK80 raw files -> pulse-compressed, calibrated Sv, TS and split-beam angles.

Reading uses ``echopype.open_raw`` (parsing only). Pulse compression, power, angles and
calibration are done here in numpy, with the transmit replica built by echopype's own
functions (``tapered_chirp`` + ``filter_decimate_chirp``), so that every step is explicit
and can be applied in ping chunks to a restricted range window.

Conventions and decisions (see docs/calibration.md for the evidence)
--------------------------------------------------------------------
* Range. Sample ``n`` has ``r_n = n * dt * c / 2`` (``sample_time_offset`` is 0 in every
  file). The matched filter output is ``pc[n] = sum_k x[n+k] conj(y[k]) / ||y||^2`` with the
  replica ``y`` built through the same WBT and PC filters as the data, so the filter delays
  cancel and the compressed peak of a point target sits at its true range. Sv and TS are
  therefore computed with ``r_tvg = r`` (NO ``c*tau/4`` shift; echopype 0.11 subtracts
  ``c*tau_nominal/4``, a bias for pulse-compressed data). The same convention is used for
  the sphere calibration, so the gain is consistent with the data.
* Power: ``P = n_sector |mean_sector pc|^2 / 8 * ((z_er + z_et)/z_er)^2 / z_et``.
* ``TS = 10log P + 40log r + 2 alpha r - 10log(P_tx lambda^2 / (16 pi^2)) - 2 G``
  ``Sv = 10log P + 20log r + 2 alpha r - 10log(P_tx lambda^2 c tau_eff / (32 pi^2)) - 2 G - Psi``
  with ``lambda = c / f_ref``, ``f_ref = 40 kHz`` (band centre) and ``G``/``Psi`` from the
  calibration (:class:`SystemCalibration`). No sa_correction (not defined for FM).
* Angles are mechanical, measured from the transducer FACE NORMAL (no offsets subtracted),
  ``electrical / (sensitivity * f_ref / f_nominal)`` with the 3-sector phase combination
  of echopype (beam type 17).
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal

from gasflux import beam as beam_mod
from gasflux import environment as env_mod
from gasflux.paths import data_root, load_stations
from gasflux.types import BeamParams, Echogram, Environment

F_REF_HZ = 40000.0
N_SECTOR_TYPE17 = 3
Z_ET_DEFAULT = 75.0  # transducer impedance [ohm] (raw FrequencyPar and calibration XML)
DEFAULT_MAX_RANGE_M = 30.0
DEFAULT_CHUNK_PINGS = 2000
CACHE_VERSION = "io-v1"


# ----------------------------------------------------------------------------- calibration


@dataclass
class SystemCalibration:
    """Calibration that converts power to Sv / TS.

    ``gain_db`` is the time-domain (pulse-compressed) gain at ``f_ref_hz``; ``gain_f_db`` on
    ``freq_hz`` the frequency-dependent gain for TS(f). ``beam`` holds the beam at
    ``f_ref_hz``; ``beamwidth_*_f_deg`` the widths used for beam compensation versus
    frequency (offsets are taken constant). ``psi_db`` (in ``beam``) is the two-way
    equivalent beam angle at ``f_ref_hz``; Psi(f) follows ``beam.psi_db`` with 20log(fref/f).
    """

    gain_db: float
    beam: BeamParams
    freq_hz: np.ndarray
    gain_f_db: np.ndarray
    beamwidth_al_f_deg: np.ndarray
    beamwidth_at_f_deg: np.ndarray
    gain_sd_db: float = float("nan")  # standard uncertainty of gain_db
    # -10 log10(K), K = measured echo energy / (peak power * nominal tau_eff) of the sphere,
    # divided by the same ratio for the theoretical sphere echo. The echogram uses
    # tau_compressed = K * tau_eff(replica), i.e. Sv is raised by this amount (FM analogue of
    # the CW Sa correction; keeps Sv-integrated and peak-TS cross-sections consistent).
    sv_correction_db: float = 0.0
    source: str = ""
    z_et_ohm: float = Z_ET_DEFAULT

    @property
    def k_energy(self) -> float:
        return float(10 ** (-self.sv_correction_db / 10))

    def gain_at(self, f_hz):
        return np.interp(f_hz, self.freq_hz, self.gain_f_db)

    def beam_at_f(self, f_hz: float) -> BeamParams:
        return BeamParams(
            beamwidth_al_deg=float(np.interp(f_hz, self.freq_hz, self.beamwidth_al_f_deg)),
            beamwidth_at_deg=float(np.interp(f_hz, self.freq_hz, self.beamwidth_at_f_deg)),
            offset_al_deg=self.beam.offset_al_deg,
            offset_at_deg=self.beam.offset_at_deg,
            psi_db=float(beam_mod.psi_db(self.beam, f_hz)),
            f_ref_hz=float(f_hz),
        )

    def to_json(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
        return d

    @classmethod
    def from_json(cls, d: dict) -> SystemCalibration:
        d = dict(d)
        d["beam"] = BeamParams(**d["beam"])
        for k in ("freq_hz", "gain_f_db", "beamwidth_al_f_deg", "beamwidth_at_f_deg"):
            d[k] = np.asarray(d[k], float)
        return cls(**d)

    def key(self) -> str:
        return hashlib.sha1(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()[:10]


# ------------------------------------------------------------------------ signal processing


@dataclass
class TxInfo:
    """Transmit settings of one file (constant within a file in all Cryo-Seep data)."""

    fs_hz: float  # receiver (full) sampling frequency
    pulse_length_s: float
    slope: float
    f_start_hz: float
    f_stop_hz: float
    sample_interval_s: float
    f_nominal_hz: float
    z_er_ohm: float
    wbt_fil: np.ndarray
    wbt_decifac: int
    pc_fil: np.ndarray
    pc_decifac: int
    angle_sens_al: float
    angle_sens_at: float
    beam_type: int


def transmit_replica(tx: TxInfo, drop_last_hanning_zero: bool = False):
    """Filtered and decimated transmit replica ``y`` [complex] and its sampling rate.

    Built exactly as echopype 0.11 does (``tapered_chirp`` + ``filter_decimate_chirp``).
    """
    from echopype.calibrate.ek80_complex import filter_decimate_chirp, tapered_chirp

    y, _ = tapered_chirp(
        fs=tx.fs_hz,
        # stored as float32 in the raw file; echopype keeps float32, which gives
        # floor(0.000512f * 1.5e6f) = 768 samples; in float64 (0.0005119999987) it is 767.
        transmit_duration_nominal=np.array([tx.pulse_length_s], dtype=np.float32),
        slope=np.array([tx.slope]),
        transmit_frequency_start=np.array([tx.f_start_hz]),
        transmit_frequency_stop=np.array([tx.f_stop_hz]),
        drop_last_hanning_zero=drop_last_hanning_zero,
    )
    coeff = dict(
        wbt_fil=tx.wbt_fil, wbt_decifac=tx.wbt_decifac, pc_fil=tx.pc_fil, pc_decifac=tx.pc_decifac
    )
    ytx, _ = filter_decimate_chirp(coeff, y, tx.fs_hz)
    fs_dec = tx.fs_hz / (tx.wbt_decifac * tx.pc_decifac)
    return np.asarray(ytx, complex), float(fs_dec)


def autocorrelation(ytx: np.ndarray) -> np.ndarray:
    """Normalised replica autocorrelation ``conv(y, flip(conj(y))) / ||y||^2`` (peak = 1)."""
    return signal.convolve(ytx, np.flip(np.conj(ytx))) / np.sum(np.abs(ytx) ** 2)


def tau_effective(ytx: np.ndarray, fs_dec: float) -> float:
    """Effective duration of the compressed pulse ``sum|ac|^2 / (max|ac|^2 fs)`` [s]."""
    p = np.abs(autocorrelation(ytx)) ** 2
    return float(p.sum() / (p.max() * fs_dec))


def pulse_compress(x: np.ndarray, ytx: np.ndarray, n_out: int | None = None) -> np.ndarray:
    """Matched filter along axis 1 of ``x`` [ping, sample, sector], normalised by ||y||^2.

    ``out[n] = sum_k x[n+k] conj(y[k]) / ||y||^2``: the compressed peak of an echo sits at
    the sample where the echo starts. Samples beyond the end of ``x`` are taken as zero,
    so the last ``len(ytx)`` output samples are incomplete; read that many extra samples.
    """
    n = x.shape[1] if n_out is None else n_out
    kernel = np.flip(np.conj(ytx)) / np.sum(np.abs(ytx) ** 2)
    shape = [1] * x.ndim
    shape[1] = len(kernel)
    full = signal.fftconvolve(x, kernel.reshape(shape), mode="full", axes=1)
    return full[:, len(ytx) - 1 : len(ytx) - 1 + n].astype(np.complex64)


def power_from_pc(pc: np.ndarray, z_er: float, z_et: float = Z_ET_DEFAULT) -> np.ndarray:
    """Received electrical power [W] from compressed sector signals [..., sector]."""
    n_sec = pc.shape[-1]
    return (
        n_sec * np.abs(pc.mean(axis=-1)) ** 2 / 8.0 * ((z_er + z_et) / z_er) ** 2 / z_et
    )


def electrical_angles(pc: np.ndarray, beam_type: int = 17):
    """Electrical angles [deg] (alongship, athwartship) from sector signals [..., sector]."""
    if beam_type != 17:
        raise NotImplementedError("only 3-sector transducers (beam type 17)")
    star, port, fore = pc[..., 0], pc[..., 1], pc[..., 2]
    fac1 = np.degrees(np.angle(fore * np.conj(star)))
    fac2 = np.degrees(np.angle(fore * np.conj(port)))
    return (fac1 + fac2) / np.sqrt(3.0), fac2 - fac1


def mechanical_angles(pc: np.ndarray, tx: TxInfo, f_hz: float = F_REF_HZ):
    """Face-normal mechanical angles [deg] (no offsets subtracted).

    Sensitivity is scaled to ``f_hz`` (``sens * f / f_nominal``) as in echopype.
    """
    e_al, e_at = electrical_angles(pc, tx.beam_type)
    s = f_hz / tx.f_nominal_hz
    return e_al / (tx.angle_sens_al * s), e_at / (tx.angle_sens_at * s)


def range_axis(n: int, sample_interval_s: float, c: float) -> np.ndarray:
    """Range of sample ``n`` [m]: ``n * dt * c / 2`` (no TVG shift, see module docstring)."""
    return np.arange(n) * sample_interval_s * c / 2.0


def ts_from_power(p, r, c, alpha, ptx, gain_db, f_hz=F_REF_HZ):
    """Uncompensated TS [dB] (r in m, alpha in dB/m)."""
    lam = c / f_hz
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            10 * np.log10(p) + 40 * np.log10(r) + 2 * alpha * r
            - 10 * np.log10(ptx * lam**2 / (16 * np.pi**2)) - 2 * gain_db
        )


def sv_from_power(p, r, c, alpha, ptx, gain_db, psi_db, tau_eff, f_hz=F_REF_HZ):
    """Sv [dB re 1 m^-1]."""
    lam = c / f_hz
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            10 * np.log10(p) + 20 * np.log10(r) + 2 * alpha * r
            - 10 * np.log10(ptx * lam**2 * c * tau_eff / (32 * np.pi**2))
            - 2 * gain_db - psi_db
        )


def baseband_to_true_frequency(f_bb: np.ndarray, fs_dec: float, f_centre: float = F_REF_HZ):
    """Map baseband FFT frequencies of the decimated complex signal to acoustic frequency.

    The decimated band is aliased; the acoustic frequency is the alias of ``f_bb`` (modulo
    ``fs_dec``) nearest to ``f_centre``.
    """
    return f_centre + np.mod(np.asarray(f_bb) - f_centre + fs_dec / 2, fs_dec) - fs_dec / 2


def band_shift_hz(fs_dec: float, f_centre: float = F_REF_HZ) -> float:
    """Baseband frequency at which the acoustic band centre appears in decimated data."""
    return float(np.mod(f_centre + fs_dec / 2, fs_dec) - fs_dec / 2)


def interpolated_peak(y: np.ndarray, i_peak: int, fs_dec: float, factor: int = 32, half: int = 8):
    """Sub-sample peak of a compressed complex signal ``y`` (1-D) near sample ``i_peak``.

    The band (35-45 kHz) straddles the Nyquist frequency of the decimated data, so the
    signal is first shifted to baseband 0 and then interpolated by zero padding (the signal
    is band-limited). Returns ``(|y_peak|^2, position in samples)``. The coarse 64 us
    sampling otherwise loses up to about 1.3 dB at the compressed peak (scalloping).
    """
    lo = max(i_peak - half, 0)
    hi = min(i_peak + half + 1, len(y))
    seg = np.asarray(y[lo:hi], complex)
    n = np.arange(lo, hi)
    shift = band_shift_hz(fs_dec)
    seg = seg * np.exp(-2j * np.pi * shift * n / fs_dec)
    m = len(seg)
    spec = np.fft.fft(seg)
    big = np.zeros(m * factor, complex)
    h = (m + 1) // 2
    big[:h] = spec[:h]
    if m > h:
        big[m * factor - (m - h):] = spec[h:]
    up = np.fft.ifft(big) * factor
    # restrict to the central part to avoid wrap-around artefacts
    pos = lo + np.arange(m * factor) / factor
    core = (pos >= i_peak - 1.5) & (pos <= i_peak + 1.5)
    k = np.argmax(np.abs(up) * core)
    return float(np.abs(up[k]) ** 2), float(pos[k])


def target_spectrum(
    y: np.ndarray, i_peak: int, ytx: np.ndarray, fs_dec: float,
    n_before: int = 3, n_after: int = 15, nfft: int = 512, frac: float = 0.0,
):
    """Spectrum of one compressed target echo, normalised by the replica autocorrelation.

    ``y`` is the sector-mean compressed signal (1-D, normalised by ||ytx||^2). The window is
    ``[i_peak - n_before, i_peak + n_after]`` (EK80 defaults: 0.15 m before, 0.70 m after the
    peak); the same window is applied to the autocorrelation around its peak, so that
    ``|Y(f)|^2`` is the received "peak power" of a point target at frequency ``f``.
    ``frac`` is the sub-sample position of the true peak relative to ``i_peak`` (from
    :func:`interpolated_peak`); the reference is delayed by the same amount so that both
    are truncated alike (otherwise a short leading window distorts the band edges by up
    to ~0.8 dB). Returns ``(f_acoustic [Hz], Y(f))`` sorted by frequency.
    """
    ac = autocorrelation(ytx)
    k0 = len(ytx) - 1
    lo, hi = i_peak - n_before, i_peak + n_after + 1
    if lo < 0 or hi > len(y):
        raise ValueError("target window outside the data")
    seg = y[lo:hi]
    if frac:
        # fractional delay of the (aliased, band-pass) autocorrelation: the phase uses the
        # acoustic frequency of each bin
        m = 4 * len(ac)
        pad = np.zeros(m, complex)
        pad[: len(ac)] = ac
        fb = baseband_to_true_frequency(np.fft.fftfreq(m, 1.0 / fs_dec), fs_dec)
        ac = np.fft.ifft(np.fft.fft(pad) * np.exp(-2j * np.pi * fb * frac / fs_dec))
    ref = ac[k0 - n_before : k0 + n_after + 1]
    f_bb = np.fft.fftfreq(nfft, 1.0 / fs_dec)
    spec = np.fft.fft(seg, nfft) / np.fft.fft(ref, nfft)
    f = baseband_to_true_frequency(f_bb, fs_dec)
    order = np.argsort(f)
    return f[order], spec[order]


def power_spectrum(spec: np.ndarray, n_sector: int, z_er: float, z_et: float = Z_ET_DEFAULT):
    """Received power [W] from a target spectrum of the sector-MEAN signal (cf. power_from_pc)."""
    return n_sector * np.abs(spec) ** 2 / 8.0 * ((z_er + z_et) / z_er) ** 2 / z_et


def ts_f_from_power(p_f, f_hz, r, c, alpha_f, ptx, gain_f_db):
    """TS(f) [dB], uncompensated, from received power spectrum."""
    lam = c / np.asarray(f_hz, float)
    with np.errstate(divide="ignore"):
        return (
            10 * np.log10(p_f) + 40 * np.log10(r) + 2 * np.asarray(alpha_f) * r
            - 10 * np.log10(ptx * lam**2 / (16 * np.pi**2)) - 2 * np.asarray(gain_f_db)
        )


# ------------------------------------------------------------------------------ raw files


def station_config(station: str) -> dict:
    cfg = load_stations()
    if station not in cfg["stations"]:
        raise KeyError(f"unknown station {station}; known: {list(cfg['stations'])}")
    out = dict(cfg.get("defaults", {}))
    out.update(cfg["stations"][station])
    return out


def station_files(station: str) -> list[Path]:
    """Raw files of a station in time order (all files in its ``raw_dir``)."""
    d = data_root() / station_config(station)["raw_dir"]
    files = sorted(d.glob("*.raw"))
    if not files:
        raise FileNotFoundError(f"no .raw files in {d}")
    return files


def open_raw(path: str | Path):
    """``echopype.open_raw`` with the EK80 model and warnings silenced."""
    import echopype as ep

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ep.open_raw(str(path), sonar_model="EK80")


def _single(values, name):
    v = np.unique(np.asarray(values)[np.isfinite(np.asarray(values, float))])
    if v.size != 1:
        raise ValueError(f"{name} changes within the file: {v}")
    return float(v[0])


def tx_info(ed) -> TxInfo:
    b = ed["Sonar/Beam_group1"].isel(channel=0)
    v = ed["Vendor_specific"].isel(channel=0)
    if "filter_time" in v.dims:
        v = v.isel(filter_time=0)

    def coeff(name):
        c = (v[f"{name}_coeffs_real"] + 1j * v[f"{name}_coeffs_imag"]).values
        return c[np.isfinite(c)]

    return TxInfo(
        fs_hz=float(v["receiver_sampling_frequency"].values),
        pulse_length_s=_single(b["transmit_duration_nominal"].values, "pulse length"),
        slope=_single(b["slope"].values, "slope"),
        f_start_hz=_single(b["transmit_frequency_start"].values, "f_start"),
        f_stop_hz=_single(b["transmit_frequency_stop"].values, "f_stop"),
        sample_interval_s=_single(b["sample_interval"].values, "sample interval"),
        f_nominal_hz=float(b["frequency_nominal"].values),
        z_er_ohm=float(v["impedance_transceiver"].values),
        wbt_fil=coeff("WBT"),
        wbt_decifac=int(v["WBT_deci_fac"].values),
        pc_fil=coeff("PC"),
        pc_decifac=int(v["PC_deci_fac"].values),
        angle_sens_al=float(b["angle_sensitivity_alongship"].values),
        angle_sens_at=float(b["angle_sensitivity_athwartship"].values),
        beam_type=int(b["beam_type"].values),
    )


class RawFile:
    """One opened raw file: transmit info, replica and chunked access to complex samples."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.ed = open_raw(self.path)
        self.beam_ds = self.ed["Sonar/Beam_group1"].isel(channel=0)
        sto = np.asarray(self.beam_ds["sample_time_offset"].values, float)
        if np.any(np.abs(sto[np.isfinite(sto)]) > 0):
            raise ValueError(f"{self.path.name}: non-zero sample_time_offset is not handled")
        self.tx = tx_info(self.ed)
        self.ytx, self.fs_dec = transmit_replica(self.tx)
        self.tau_eff = tau_effective(self.ytx, self.fs_dec)
        self.ping_time = self.beam_ds["ping_time"].values
        self.tx_power = np.asarray(self.beam_ds["transmit_power"].values, float)
        self.n_ping = len(self.ping_time)
        self.n_sample = self.beam_ds.sizes["range_sample"]

    def complex_samples(self, pings: slice | np.ndarray, n_sample: int) -> np.ndarray:
        """Raw complex sector samples [ping, sample, sector] (missing samples = 0)."""
        n_sample = min(n_sample, self.n_sample)
        sel = dict(ping_time=pings, range_sample=slice(0, n_sample))
        re = self.beam_ds["backscatter_r"].isel(sel).values
        im = self.beam_ds["backscatter_i"].isel(sel).values
        x = (re + 1j * im).astype(np.complex64)
        return np.nan_to_num(x, nan=0.0)

    def compressed(self, pings, n_sample: int) -> np.ndarray:
        """Pulse-compressed sector signals [ping, sample, sector] for samples < ``n_sample``."""
        x = self.complex_samples(pings, n_sample + len(self.ytx))
        return pulse_compress(x, self.ytx, n_out=min(n_sample, x.shape[1]))

    def close(self):
        self.ed = None
        self.beam_ds = None


# ------------------------------------------------------------------------------- stations

_FROM_CONFIG = object()


def station_environment(station: str, salinity_from=_FROM_CONFIG, f_ref_hz: float = F_REF_HZ):
    """CTD environment of a station.

    ``salinity_from`` defaults to the station's ``salinity_from`` in config/stations.yaml
    (EK-06: CTD-08 salinity with CTD-07 temperature, decided 2026-12-04). Pass a cast path
    to override, or ``None`` to force the station's own salinity. A cast with suspect
    salinity is refused unless a substitute is given.
    """
    cfg = station_config(station)
    if salinity_from is _FROM_CONFIG:
        salinity_from = cfg.get("salinity_from")
    with warnings.catch_warnings():
        warnings.simplefilter("error", env_mod.SuspectSalinityWarning)
        try:
            return env_mod.build_environment(cfg["ctd"], f_ref_hz, salinity_from=salinity_from)
        except env_mod.SuspectSalinityWarning as w:
            raise ValueError(
                f"{station}: CTD salinity is suspect ({w}); pass salinity_from=<cast>"
            ) from None


def water_column_means(env: Environment, transducer_depth_m: float, path_m: float = 15.0):
    """Harmonic-mean sound speed and mean absorption from the transducer over ``path_m``."""
    return env_mod.path_means(env, transducer_depth_m, transducer_depth_m + path_m)


def transmit_power_table(station: str) -> list[dict]:
    """Transmit power per file (and the ping segments of constant power) of a station."""
    rows = []
    offset = 0
    for path in station_files(station):
        ed = open_raw(path)
        b = ed["Sonar/Beam_group1"].isel(channel=0)
        pw = np.asarray(b["transmit_power"].values, float)
        pt = b["ping_time"].values
        change = np.flatnonzero(np.diff(pw) != 0) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [len(pw)]])
        rows.append(dict(
            file=path.name, n_ping=len(pw), ping_index_start=offset,
            t_start=str(pt[0])[:19], t_end=str(pt[-1])[:19],
            power_w=sorted(set(pw.tolist())),
            segments=[(float(pw[a]), offset + int(a), offset + int(e)) for a, e in zip(starts, ends)],
        ))
        offset += len(pw)
    return rows


@dataclass
class _Context:
    station: str
    cal: SystemCalibration
    env: Environment
    c: float
    alpha: float
    transducer_depth_m: float
    max_range_m: float


def _context(station, cal, salinity_from, max_range_m) -> _Context:
    if cal is None:
        from gasflux.calibration import load_calibration

        cal = load_calibration()
    cfg = station_config(station)
    env = station_environment(station, salinity_from)
    td = float(cfg["transducer_depth_m"])
    c, alpha = water_column_means(env, td)
    return _Context(station, cal, env, c, alpha, td, float(max_range_m))


def _calibrate_chunk(rf: RawFile, pc: np.ndarray, ctx: _Context, ping_idx: np.ndarray,
                     ping_offset: int) -> Echogram:
    tx = rf.tx
    n = pc.shape[1]
    r = range_axis(n, tx.sample_interval_s, ctx.c)
    r_safe = np.where(r > 0, r, np.nan)
    p = power_from_pc(pc, tx.z_er_ohm, ctx.cal.z_et_ohm)
    ptx = rf.tx_power[ping_idx][:, None]
    tau_c = rf.tau_eff * ctx.cal.k_energy
    sv = sv_from_power(p, r_safe, ctx.c, ctx.alpha, ptx, ctx.cal.gain_db, ctx.cal.beam.psi_db,
                       tau_c)
    ts = ts_from_power(p, r_safe, ctx.c, ctx.alpha, ptx, ctx.cal.gain_db)
    al, at = mechanical_angles(pc, tx)
    powers = np.unique(rf.tx_power[ping_idx])
    if powers.size != 1:
        raise ValueError("transmit power changes within a chunk")
    return Echogram(
        station=ctx.station,
        ping_time=rf.ping_time[ping_idx],
        range_m=r,
        sv_db=sv.astype(np.float32),
        ts_db=ts.astype(np.float32),
        theta_al_deg=al.astype(np.float32),
        theta_at_deg=at.astype(np.float32),
        beam=ctx.cal.beam,
        transducer_depth_m=ctx.transducer_depth_m,
        sound_speed=ctx.c,
        absorption_db_m=ctx.alpha,
        f_start_hz=tx.f_start_hz,
        f_stop_hz=tx.f_stop_hz,
        pulse_length_s=tx.pulse_length_s,
        tau_compressed_s=tau_c,
        tx_power_w=float(powers[0]),
        meta=dict(
            file=rf.path.name,
            ping_index=ping_offset + np.asarray(ping_idx),
            tau_eff_replica_s=rf.tau_eff,
            k_energy=ctx.cal.k_energy,
            gain_db=ctx.cal.gain_db,
            calibration=ctx.cal.source,
            calibration_key=ctx.cal.key(),
            environment=ctx.env.source,
            range_convention="r = n*dt*c/2 at the compressed peak; TVG uses r (no c*tau/4)",
            ts_note="sample values; a target's peak can fall between samples (up to "
                    "-0.8 dB); use ts_spectra()/interpolated_peak for single targets",
            sample_interval_s=tx.sample_interval_s,
        ),
    )


def iter_raw_chunks(station: str, *, cal: SystemCalibration | None = None,
                    salinity_from=_FROM_CONFIG, max_range_m: float = DEFAULT_MAX_RANGE_M,
                    chunk_pings: int = DEFAULT_CHUNK_PINGS, tx_power_w: float | None = None,
                    files: Iterable[str] | None = None) -> Iterator[Echogram]:
    """Echogram chunks computed from the raw files (no cache). See :func:`load_echograms`."""
    ctx = _context(station, cal, salinity_from, max_range_m)
    offset = 0
    for path in station_files(station):
        rf = RawFile(path)
        try:
            if files is not None and path.name not in set(files):
                continue
            n_keep = min(int(np.floor(max_range_m / (rf.tx.sample_interval_s * ctx.c / 2))) + 1,
                         rf.n_sample)
            for k0 in range(0, rf.n_ping, chunk_pings):
                idx = np.arange(k0, min(k0 + chunk_pings, rf.n_ping))
                if tx_power_w is not None:
                    idx = idx[rf.tx_power[idx] == tx_power_w]
                if idx.size == 0:
                    continue
                for power in np.unique(rf.tx_power[idx]):
                    sub = idx[rf.tx_power[idx] == power]
                    pc = rf.compressed(sub, n_keep)
                    yield _calibrate_chunk(rf, pc, ctx, sub, offset)
        finally:
            offset += rf.n_ping
            rf.close()


# ---------------------------------------------------------------------------------- cache

_ARRAYS = ("sv_db", "ts_db", "theta_al_deg", "theta_at_deg")


def cache_dir(station: str) -> Path:
    return data_root() / "cache" / "echograms" / station


def _cache_key(ctx: _Context, path: Path) -> str:
    d = dict(v=CACHE_VERSION, cal=ctx.cal.key(), c=round(ctx.c, 4), a=round(ctx.alpha, 7),
             r=ctx.max_range_m, f=path.name, size=path.stat().st_size, env=ctx.env.source)
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def build_cache(station: str, *, cal: SystemCalibration | None = None,
                salinity_from=_FROM_CONFIG, max_range_m: float = DEFAULT_MAX_RANGE_M,
                chunk_pings: int = DEFAULT_CHUNK_PINGS, force: bool = False,
                verbose: bool = False) -> dict:
    """Write the calibrated echogram of every raw file of a station to
    ``<DATA_ROOT>/cache/echograms/<station>/<file stem>/`` (float32 .npy, memory-mappable).

    Returns timing and size information.
    """
    ctx = _context(station, cal, salinity_from, max_range_m)
    t0 = time.time()
    info = dict(station=station, files=[])
    offset = 0
    for path in station_files(station):
        out = cache_dir(station) / path.stem
        key = _cache_key(ctx, path)
        meta_p = out / "meta.json"
        if not force and meta_p.exists() and json.loads(meta_p.read_text())["key"] == key:
            n = json.loads(meta_p.read_text())["n_ping"]
            offset += n
            info["files"].append(dict(file=path.name, cached=True))
            continue
        t1 = time.time()
        rf = RawFile(path)
        n_keep = min(int(np.floor(max_range_m / (rf.tx.sample_interval_s * ctx.c / 2))) + 1,
                     rf.n_sample)
        out.mkdir(parents=True, exist_ok=True)
        mm = {
            k: np.lib.format.open_memmap(out / f"{k}.npy", mode="w+", dtype=np.float32,
                                         shape=(rf.n_ping, n_keep))
            for k in _ARRAYS
        }
        first = None
        for k0 in range(0, rf.n_ping, chunk_pings):
            idx = np.arange(k0, min(k0 + chunk_pings, rf.n_ping))
            for power in np.unique(rf.tx_power[idx]):
                sub = idx[rf.tx_power[idx] == power]
                eg = _calibrate_chunk(rf, rf.compressed(sub, n_keep), ctx, sub, offset)
                for k in _ARRAYS:
                    mm[k][sub] = getattr(eg, k)
                first = first or eg
        for a in mm.values():
            a.flush()
        del mm
        np.save(out / "ping_time.npy", rf.ping_time.astype("datetime64[ns]"))
        np.save(out / "tx_power_w.npy", rf.tx_power)
        np.save(out / "range_m.npy", first.range_m)
        meta = dict(
            key=key, file=path.name, n_ping=rf.n_ping, n_range=n_keep, ping_index_start=offset,
            sound_speed=ctx.c, absorption_db_m=ctx.alpha, transducer_depth_m=ctx.transducer_depth_m,
            f_start_hz=rf.tx.f_start_hz, f_stop_hz=rf.tx.f_stop_hz,
            pulse_length_s=rf.tx.pulse_length_s, tau_compressed_s=first.tau_compressed_s,
            beam=asdict(ctx.cal.beam),
            meta={k: v for k, v in first.meta.items() if k != "ping_index"},
        )
        meta_p.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        offset += rf.n_ping
        rf.close()
        info["files"].append(dict(file=path.name, cached=False, seconds=round(time.time() - t1, 1)))
        if verbose:
            print(info["files"][-1], flush=True)
    info["seconds"] = round(time.time() - t0, 1)
    info["bytes"] = int(sum(p.stat().st_size for p in cache_dir(station).rglob("*") if p.is_file()))
    return info


def _cached_files(station: str) -> list[dict]:
    out = []
    for path in station_files(station):
        meta_p = cache_dir(station) / path.stem / "meta.json"
        if not meta_p.exists():
            return []
        out.append(json.loads(meta_p.read_text(encoding="utf-8")))
    return out


def _echogram_from_cache(station: str, m: dict, sl: slice) -> Echogram:
    d = cache_dir(station) / Path(m["file"]).stem
    arr = {k: np.load(d / f"{k}.npy", mmap_mode="r")[sl] for k in _ARRAYS}
    pw = np.load(d / "tx_power_w.npy")[sl]
    if np.unique(pw).size != 1:
        raise ValueError("transmit power changes within the requested pings")
    meta = dict(m["meta"])
    meta["ping_index"] = m["ping_index_start"] + np.arange(m["n_ping"])[sl]
    meta["file"] = m["file"]
    return Echogram(
        station=station, ping_time=np.load(d / "ping_time.npy")[sl],
        range_m=np.load(d / "range_m.npy"),
        sv_db=np.asarray(arr["sv_db"]), ts_db=np.asarray(arr["ts_db"]),
        theta_al_deg=np.asarray(arr["theta_al_deg"]), theta_at_deg=np.asarray(arr["theta_at_deg"]),
        beam=BeamParams(**m["beam"]), transducer_depth_m=m["transducer_depth_m"],
        sound_speed=m["sound_speed"], absorption_db_m=m["absorption_db_m"],
        f_start_hz=m["f_start_hz"], f_stop_hz=m["f_stop_hz"], pulse_length_s=m["pulse_length_s"],
        tau_compressed_s=m["tau_compressed_s"], tx_power_w=float(pw[0]), meta=meta,
    )


def load_echograms(
    station: str,
    *,
    cal: SystemCalibration | None = None,
    salinity_from=_FROM_CONFIG,
    max_range_m: float = DEFAULT_MAX_RANGE_M,
    chunk_pings: int = DEFAULT_CHUNK_PINGS,
    tx_power_w: float | None = None,
    use_cache: bool = True,
) -> Iterator[Echogram]:
    """Calibrated echogram of a station as an iterator of ping chunks.

    Each chunk is an :class:`Echogram` from ONE raw file with ONE transmit power;
    ``meta["ping_index"]`` holds the station-wide ping index (all raw files of the station in
    time order, counting every ping). ``tx_power_w`` selects pings with that power (EK-02 has
    files at 225 W and 45 W, EK-04 one at 225 W). Range covers ``0..max_range_m`` from the
    transducer, i.e. well below the seabed (12-14 m) for noise estimation.

    With ``use_cache`` the cached arrays (built on first use by :func:`build_cache`, keyed on
    calibration, environment and range) are memory-mapped; otherwise the raw files are
    processed chunk by chunk.
    """
    if not use_cache:
        yield from iter_raw_chunks(station, cal=cal, salinity_from=salinity_from,
                                   max_range_m=max_range_m, chunk_pings=chunk_pings,
                                   tx_power_w=tx_power_w)
        return
    ctx = _context(station, cal, salinity_from, max_range_m)
    metas = _cached_files(station)
    if not metas or any(m["key"] != _cache_key(ctx, station_files(station)[i])
                        for i, m in enumerate(metas)):
        build_cache(station, cal=ctx.cal, salinity_from=salinity_from, max_range_m=max_range_m)
        metas = _cached_files(station)
    for m in metas:
        pw = np.load(cache_dir(station) / Path(m["file"]).stem / "tx_power_w.npy")
        for k0 in range(0, m["n_ping"], chunk_pings):
            k1 = min(k0 + chunk_pings, m["n_ping"])
            seg_p = pw[k0:k1]
            # split at power changes
            cuts = np.concatenate([[0], np.flatnonzero(np.diff(seg_p) != 0) + 1, [k1 - k0]])
            for a, b in zip(cuts[:-1], cuts[1:]):
                if tx_power_w is not None and seg_p[a] != tx_power_w:
                    continue
                yield _echogram_from_cache(station, m, slice(k0 + a, k0 + b))


def load_echogram(station: str, ping_index: slice | None = None, **kw) -> Echogram:
    """One Echogram for a contiguous station-wide ping range (from the cache).

    The pings must come from one file and one transmit power (use :func:`load_echograms`
    to iterate over a whole station).
    """
    chunks = []
    sel = ping_index or slice(None)
    for eg in load_echograms(station, chunk_pings=10**9, **kw):
        pi = eg.meta["ping_index"]
        lo = 0 if sel.start is None else sel.start
        hi = np.inf if sel.stop is None else sel.stop
        keep = (pi >= lo) & (pi < hi)
        if keep.any():
            chunks.append((eg, keep))
    if len(chunks) != 1:
        raise ValueError(f"ping range spans {len(chunks)} files/power segments; iterate instead")
    eg, keep = chunks[0]
    for k in ("ping_time", *_ARRAYS):
        setattr(eg, k, getattr(eg, k)[keep])
    eg.meta["ping_index"] = eg.meta["ping_index"][keep]
    return eg


# ---------------------------------------------------------------------------- TS(f) spectra


@dataclass
class TargetSpectra:
    """TS(f) of single targets (package 2.3). Arrays are ``[n_target]`` or ``[n_target, n_f]``."""

    freq_hz: np.ndarray
    ping_index: np.ndarray
    range_m: np.ndarray  # refined to the interpolated compressed peak
    ts_peak_db: np.ndarray  # time-domain TS at the interpolated peak, uncompensated
    theta_al_deg: np.ndarray  # face-normal angles at the peak (power-weighted, +-1 sample)
    theta_at_deg: np.ndarray
    angle_sd_deg: np.ndarray  # max of the al/at SD over the main lobe (+-1 sample)
    ts_f_uncomp_db: np.ndarray
    compensation_f_db: np.ndarray  # two-way, with bw(f) of the calibration and its offsets
    ts_f_db: np.ndarray  # compensated
    meta: dict = field(default_factory=dict)


def ts_spectra(
    station: str,
    targets: Iterable[tuple[int, float]],
    *,
    cal: SystemCalibration | None = None,
    salinity_from=_FROM_CONFIG,
    search_m: float = 0.1,
    n_before: int = 3,
    n_after: int = 15,
    nfft: int = 512,
    f_band: tuple[float, float] = (35000.0, 45000.0),
) -> TargetSpectra:
    """Calibrated TS(f), 35-45 kHz, for ``(station ping_index, range_m)`` targets.

    For each target the compressed peak is searched within ``+-search_m`` of ``range_m``.
    The spectrum is taken over ``n_before``/``n_after`` samples around the peak (EK80
    default 0.15 m / 0.70 m; shorten ``n_after`` for closely spaced targets), normalised by
    the replica autocorrelation in the same window, and calibrated with the
    frequency-dependent gain G(f) and path-mean absorption alpha(f). Compensation uses the
    calibration beam scaled as 1/f. Results are in the input order.
    """
    tl = [(int(p), float(r)) for p, r in targets]
    ctx = _context(station, cal, salinity_from, DEFAULT_MAX_RANGE_M)
    files = station_files(station)
    # station ping index -> file
    starts, counts = [], []
    off = 0
    for path in files:
        meta_p = cache_dir(station) / path.stem / "meta.json"
        if meta_p.exists():
            n = json.loads(meta_p.read_text())["n_ping"]
        else:
            n = open_raw(path)["Sonar/Beam_group1"].sizes["ping_time"]
        starts.append(off)
        counts.append(n)
        off += n
    starts = np.array(starts)
    n_t = len(tl)
    out = None
    res = {}
    for fi, path in enumerate(files):
        mine = [i for i, (p, _) in enumerate(tl) if starts[fi] <= p < starts[fi] + counts[fi]]
        if not mine:
            continue
        rf = RawFile(path)
        tx = rf.tx
        r_max = max(tl[i][1] for i in mine) + search_m + (n_after + 5) * tx.sample_interval_s * ctx.c / 2
        n_keep = min(int(np.ceil(r_max / (tx.sample_interval_s * ctx.c / 2))) + 1, rf.n_sample)
        local = np.array([tl[i][0] - starts[fi] for i in mine])
        upings, inv = np.unique(local, return_inverse=True)
        pc = rf.compressed(upings, n_keep)
        r = range_axis(n_keep, tx.sample_interval_s, ctx.c)
        p_all = power_from_pc(pc, tx.z_er_ohm, ctx.cal.z_et_ohm)
        y_all = pc.mean(axis=-1)
        al_all, at_all = mechanical_angles(pc, tx)
        for j, ti in enumerate(mine):
            k = inv[j]
            r0 = tl[ti][1]
            win = np.flatnonzero(np.abs(r - r0) <= search_m)
            win = win[(win >= 1) & (win < n_keep - n_after - 1)]
            if win.size == 0:
                res[ti] = None
                continue
            i_pk = int(win[np.argmax(p_all[k, win])])
            p_pk, pos = interpolated_peak(y_all[k], i_pk, rf.fs_dec)
            r_pk = pos * tx.sample_interval_s * ctx.c / 2
            p_w = pc.shape[-1] * p_pk / 8.0 * ((tx.z_er_ohm + ctx.cal.z_et_ohm) / tx.z_er_ohm) ** 2 / ctx.cal.z_et_ohm
            ptx = float(rf.tx_power[upings[k]])
            ts_pk = ts_from_power(p_w, r_pk, ctx.c, ctx.alpha, ptx, ctx.cal.gain_db)
            w = p_all[k, i_pk - 1 : i_pk + 2]
            al = float(np.sum(w * al_all[k, i_pk - 1 : i_pk + 2]) / w.sum())
            at = float(np.sum(w * at_all[k, i_pk - 1 : i_pk + 2]) / w.sum())
            sd = float(max(np.std(al_all[k, i_pk - 1 : i_pk + 2]), np.std(at_all[k, i_pk - 1 : i_pk + 2])))
            try:
                f, spec = target_spectrum(y_all[k], i_pk, rf.ytx, rf.fs_dec, n_before, n_after, nfft,
                                          frac=pos - i_pk)
            except ValueError:
                res[ti] = None
                continue
            band = (f >= f_band[0]) & (f <= f_band[1])
            fb = f[band]
            depth = ctx.transducer_depth_m + r_pk
            from gasflux.calibration import path_absorption

            a_f = path_absorption(ctx.env, fb, ctx.transducer_depth_m, depth)
            p_f = power_spectrum(spec[band], pc.shape[-1], tx.z_er_ohm, ctx.cal.z_et_ohm)
            ts_u = ts_f_from_power(p_f, fb, r_pk, ctx.c, a_f, ptx, ctx.cal.gain_at(fb))
            bw_al = np.interp(fb, ctx.cal.freq_hz, ctx.cal.beamwidth_al_f_deg)
            bw_at = np.interp(fb, ctx.cal.freq_hz, ctx.cal.beamwidth_at_f_deg)
            x2 = (2 * (al - ctx.cal.beam.offset_al_deg) / bw_al) ** 2
            y2 = (2 * (at - ctx.cal.beam.offset_at_deg) / bw_at) ** 2
            comp = beam_mod.HALF_BEAMWIDTH_TWOWAY_DB * np.maximum(
                x2 + y2 - beam_mod.CROSS_TERM * x2 * y2, np.maximum(x2, y2))
            res[ti] = (fb, r_pk, ts_pk, al, at, sd, ts_u, comp)
        rf.close()
    good = [v for v in res.values() if v is not None]
    if not good:
        raise ValueError("no target could be evaluated")
    fb = good[0][0]
    nf = len(fb)
    nan_row = np.full(nf, np.nan)
    rows = [res.get(i) for i in range(n_t)]

    def col(j, scalar=True):
        return np.array([(np.nan if scalar else nan_row) if v is None else v[j] for v in rows])

    ts_u = col(6, False)
    comp = col(7, False)
    out = TargetSpectra(
        freq_hz=fb, ping_index=np.array([p for p, _ in tl]), range_m=col(1),
        ts_peak_db=col(2), theta_al_deg=col(3), theta_at_deg=col(4), angle_sd_deg=col(5),
        ts_f_uncomp_db=ts_u, compensation_f_db=comp, ts_f_db=ts_u + comp,
        meta=dict(station=station, n_before=n_before, n_after=n_after, nfft=nfft,
                  calibration=ctx.cal.source, sound_speed=ctx.c),
    )
    return out
