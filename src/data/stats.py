"""Spectral statistics of the training split.

These functions supply the data-driven initialisation for the Learnable
Spectral Decomposition. Starting the band centres at the genuine dominant
periods of each dataset (24 h and 168 h for ETTh1, 144 steps for Weather, and
so on) rather than at an arbitrary linear grid is what lets the bands converge
to interpretable passbands instead of drifting into each other.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

#: Minimum spacing between two band centres, in natural-log frequency units.
MIN_BAND_SEPARATION = float(np.log(2.0) / 2.0)


def welch_periodogram(
    series: np.ndarray, nperseg: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Average Welch power spectral density over all variables.

    Returns normalised frequencies in [0, 0.5] cycles/sample and the mean PSD.
    """
    if series.ndim == 1:
        series = series[:, None]
    n_samples = series.shape[0]
    if nperseg is None:
        nperseg = int(min(1024, max(64, 2 ** int(np.floor(np.log2(n_samples / 8))))))
    nperseg = min(nperseg, n_samples)

    freqs, power = welch(series, nperseg=nperseg, axis=0, scaling="spectrum")
    return freqs, power.mean(axis=1)


def dominant_periods(
    series: np.ndarray,
    n_peaks: int = 3,
    min_period: int = 3,
    max_period: int | None = None,
) -> list[float]:
    """Periods (in samples) of the strongest non-DC spectral peaks."""
    freqs, power = welch_periodogram(series)

    valid = freqs > 0
    if max_period is not None:
        valid &= freqs >= 1.0 / max_period
    valid &= freqs <= 1.0 / min_period
    if not valid.any():
        return []

    freqs, power = freqs[valid], power[valid]
    order = np.argsort(power)[::-1][:n_peaks]
    return [float(1.0 / freqs[i]) for i in sorted(order, key=lambda i: -power[i])]


def band_centres_from_series(
    series: np.ndarray,
    n_bands: int,
    known_periods: list[int] | None = None,
    seq_len: int | None = None,
) -> np.ndarray:
    """Initial LSD band centres as normalised frequencies in (0, 0.5].

    Candidates are gathered in order of trustworthiness -- the dataset's known
    physical periods first, then peaks of the periodogram, then a log-spaced
    grid as a last resort -- and slots are filled in that order. The list is
    sorted only on the way out. Sorting before selecting would be a bug: the
    periodogram of a long training series is dominated by very low frequencies,
    so the lowest-frequency junk would displace the grounded daily cycle.
    """
    nyquist = 0.5
    # Nothing below one cycle per window is identifiable from that window, so
    # both the known periods and the periodogram are bounded by the lookback.
    longest = float(seq_len) if seq_len else None

    candidates: list[float] = []

    def offer(period: float) -> None:
        if period < 2:
            return
        if longest is not None and period > longest:
            return
        candidates.append(1.0 / float(period))

    for period in known_periods or []:
        offer(float(period))

    if series.size:
        for period in dominant_periods(series, n_peaks=max(n_bands * 3, 6),
                                       max_period=int(longest) if longest else None):
            offer(period)

    # Fallback grid over the resolvable range. The endpoints are dropped so a
    # spare slot never lands on Nyquist, which for every dataset here is
    # measurement noise rather than signal.
    lowest = max(1.0 / longest if longest else 0.02, 1e-3)
    for value in np.geomspace(lowest, nyquist, num=n_bands + 2)[1:-1]:
        candidates.append(float(value))

    chosen: list[float] = []
    for value in candidates:
        if not 0.0 < value <= nyquist:
            continue
        # Distinctness is relative: two centres an absolute 1e-3 apart are
        # different bands near Nyquist but the same band near DC. Half an
        # octave is the loosest spacing at which two branches still learn
        # different things; below it they duplicate each other and one band
        # of the decomposition is wasted.
        if all(abs(np.log(value) - np.log(u)) > MIN_BAND_SEPARATION for u in chosen):
            chosen.append(value)
        if len(chosen) == n_bands:
            break
    while len(chosen) < n_bands:
        chosen.append(float(np.clip(nyquist * (len(chosen) + 1) / (n_bands + 1),
                                    1e-3, nyquist)))

    return np.sort(np.asarray(chosen[:n_bands], dtype=np.float32))
