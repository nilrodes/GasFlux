"""Physical constants and agreed processing settings (docs/method.md)."""

G = 9.830  # m/s^2, local gravity at 77.8 N (WGS84)
R_GAS = 8.31446261815324  # J/(mol K)
P_ATM = 101325.0  # Pa
T0_K = 273.15
STP_PRESSURE_PA = 101325.0
STP_TEMPERATURE_K = 273.15

# CH4 (pure, ideal gas)
CH4_MOLAR_MASS = 0.016043  # kg/mol
CH4_GAMMA = 1.31  # ratio of specific heats near 0 degC

# Processing settings
LAYER_THICKNESS_M = 0.5
MIN_RANGE_M = 3.0  # from the transducer
SEABED_BACKSTEP_M = 0.5
STREAM_WINDOW_S = 30.0
MIN_BEAM_DB = -3.0  # two-way B(theta_stream); -6 dB is the sensitivity case
SENSITIVITY_BEAM_DB = -6.0
ECHO_LENGTH_RATIO = (0.8, 1.8)  # relative to the nominal compressed pulse
MAX_ANGLE_SD_DEG = 1.0
MAX_COMPENSATION_DB = 3.0  # two-way
NOISE_ACTIVITY_PERCENTILE = 99.0
# Second flux estimate (per-sample beam compensation); cap sensitivity cases 9 and 24 dB
SAMPLE_COMP_CAP_DB = 15.0
SAMPLE_COMP_SNR_DB = 3.0
# Largest equivalent radius counted as ONE bubble in <V>/<sigma_bs>. Echoes implying more rise at
# the same speed as the rest (a single bubble that size would rise >= 0.32 m/s, Mendelson 1967), so
# they are taken as groups: their energy stays in Sigma sigma. Sensitivity case: no limit (25 mm).
MAX_BUBBLE_RADIUS_M = 10e-3
NO_LIMIT_RADIUS_M = 25e-3
