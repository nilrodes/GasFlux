# Method

Echo integration of a single bubble stream, scaled by its single-target size statistics.

## Flux per ping *t* and layer *z* (thickness Δz = 0.5 m)

1. Integrate the calibrated volume backscatter over the layer (Ψ is the equivalent beam angle):
   `I = Σ_samples s_v Ψ r² dr = Σ_i σ_bs,i B(θ_i)`
2. Each station targets one bubble stream, so all bubbles in a layer share the stream angle θ_s,
   taken from energy-weighted split-beam angles (30 s × 0.5 m cells): `Σσ = I / B(θ_s)`.
   Layers with a two-way beam pattern below −3 dB are excluded.
3. Flow rate: `Q = w · Σσ / Δz · ⟨V⟩ / ⟨σ_bs⟩`, with w the vertical rise speed, and ⟨V⟩ and ⟨σ_bs⟩
   number-weighted means of the beam-compensated single-target size distribution in that layer.
4. Molar flux: `n = P Q / (R T)`, with P and T from the CTD profile at the layer depth.

The station value is the mean of the layer time means, weighted by the number of valid pings.

## Second estimate (bounding case)

Every range sample is compensated with its own split-beam angle, capped at 15 dB two-way (9 and
24 dB as sensitivity cases).

## Scattering and size

Bubbles are far above resonance at 35–45 kHz. σ_bs is computed for an oblate gas spheroid
insonified along its minor axis, averaged over tilt and frequency, and validated against Anderson
(1950) for a sphere. The central case uses a constant aspect ratio of 1.8 (from GoPro video at
station EK-07); 2.3 and the sphere are sensitivity cases.

## Single targets

Echo length 0.8–1.8 × the nominal compressed pulse, angle standard deviation ≤ 1°, one-way beam
compensation limit 3 dB, threshold −70 dB uncompensated TS. Equivalent radii above 10 mm are taken
as groups of bubbles: they are left out of ⟨V⟩/⟨σ_bs⟩, but their energy stays in Σσ.

## Gas

Pure CH4, ideal gas. STP is 273.15 K and 101325 Pa.
