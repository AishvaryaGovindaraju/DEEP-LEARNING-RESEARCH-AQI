"""
Distance-Weighted Multi-Source Transfer (DWMST).

New contribution added 2026-12 to address the single most honestly-documented
weakness in this project's results (see progress.txt Section 2 and
results/04_zero_shot_transfer_summary.csv): zero-shot spatial transfer from a
single source station (Anand Vihar) to the other 4 CPCB stations currently
loses to Persistence and Seasonal-Naive for every deep-learning architecture
benchmarked, including mu-Gate.

Mechanism: rather than transferring from one source station, combine the
zero-shot predictions of models independently trained on EVERY OTHER station
(leave-one-station-out), weighted by inverse geographic distance from each
source station to the target station (Shepard's inverse-distance weighting,
Shepard 1968 -- a classical geostatistical interpolation method, applied here
to combine deep-learning forecasters rather than to interpolate a scalar
field). This is:
  - Still strictly zero-shot: no model ever sees the target station's data,
    labels, or fitted statistics during training; the only target-station
    information used is its publicly known latitude/longitude, fixed a priori
    and unrelated to its pollutant time series.
  - Training-free at the ensemble level: combining already-trained per-station
    checkpoints via a closed-form distance weight requires no additional
    gradient-based training, keeping with this project's low-compute,
    edge-deployable framing (see progress.txt Section 3, "Architecture
    overhead").
  - NOTE ON A CONCURRENT PAPER: a title- and DOI-level search hit exists for
    a closely-titled paper, "Short-horizon PM2.5 forecasting from multi-
    station networks: a mask-aware, leakage-safe framework" (Environmental
    Monitoring and Assessment, DOI 10.1007/s10661-026-15365-3, also indexed
    on PubMed). Its full text was not retrievable in this session (closed
    access, no open-access route found via Unpaywall/Semantic
    Scholar/PMC/Crossref-TDM), so neither its authorship nor its specific
    methodology could be independently confirmed here -- do NOT cite this
    paper's authors or method (e.g. any specific architecture name) in the
    manuscript without first obtaining the actual text (institutional
    access, or the authors' own copy) and reading it directly. DWMST's own
    design rationale below stands independent of that paper either way:
    reusing independently-trained single-station checkpoints and combining
    them post hoc (rather than training one model jointly across stations)
    is training-free at the ensemble level, modular (any station can be
    added or removed without retraining the others), and suited to a
    network where stations may go offline independently -- the exact
    telemetry-failure setting this project studies.

Station coordinates are the real CPCB CAAQMS station locations already
documented in DATA_DICTIONARY.md (Section 1, "Monitoring Station Profiles").
"""
from math import radians, sin, cos, sqrt, atan2

STATION_COORDS = {
    'anand_vihar': (28.65, 77.31),
    'bawana': (28.79, 77.03),
    'dtu': (28.75, 77.11),
    'vivek_vihar': (28.67, 77.32),
    'wazirpur': (28.69, 77.16),
}

EARTH_RADIUS_KM = 6371.0


def haversine_km(coord_a, coord_b):
    """Great-circle distance (km) between two (lat, lon) pairs in decimal degrees."""
    lat1, lon1 = coord_a
    lat2, lon2 = coord_b
    phi1, phi2 = radians(lat1), radians(lat2)
    dphi = radians(lat2 - lat1)
    dlambda = radians(lon2 - lon1)
    a = sin(dphi / 2) ** 2 + cos(phi1) * cos(phi2) * sin(dlambda / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return EARTH_RADIUS_KM * c


def station_distances(target_station, source_stations, coords=None):
    """Haversine distance (km) from target_station to each of source_stations."""
    coords = coords or STATION_COORDS
    t = coords[target_station]
    return {s: haversine_km(t, coords[s]) for s in source_stations}


def idw_weights(target_station, source_stations, power=2.0, coords=None, epsilon_km=1e-3):
    """
    Shepard's inverse-distance weights: w_s = (1 / (d_s + eps)^power) / sum_s'(...).

    power=2.0 is the default (standard Shepard's method / inverse-square
    weighting); power is exposed as a parameter so the experiment script can
    run a small sensitivity ablation (power in {1, 2, 3}) rather than
    reporting a single untested hyperparameter choice.
    """
    dists = station_distances(target_station, source_stations, coords=coords)
    inv = {s: 1.0 / ((d + epsilon_km) ** power) for s, d in dists.items()}
    total = sum(inv.values())
    weights = {s: v / total for s, v in inv.items()}
    return weights, dists


def combine_predictions(preds_by_source, weights):
    """
    preds_by_source: dict station -> (N, H) numpy array of raw-unit predictions,
      all built from the SAME target station's test windows (so shapes match).
    weights: dict station -> float, assumed to sum to 1.0 (e.g. from idw_weights).
    Returns the (N, H) weighted-average ensemble prediction.
    """
    import numpy as np
    stations = list(preds_by_source.keys())
    stacked = np.stack([preds_by_source[s] for s in stations], axis=0)  # (S, N, H)
    w = np.array([weights[s] for s in stations], dtype=np.float64).reshape(-1, 1, 1)
    return (stacked * w).sum(axis=0)
