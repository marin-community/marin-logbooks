# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Timing consistency check on two public strain series, without attempting event detection."""

from pathlib import Path

import numpy as np
from scipy.signal import welch
from scipy.signal.windows import tukey

RATE = 4096
LAGS = range(-40, 41)
EVENT = 15.4  # seconds after GPS 1126259447, from GWTC-1
TARGET_MS = 6.9
SCALE_TOLERANCE_MS = 1.0


def filtered(directory: Path, site: str) -> np.ndarray:
    """Whiten with 1-second Welch segments in the first 12 seconds and keep 35 to 350 Hz."""
    strain = np.loadtxt(directory / f"{site}-{site}1_GWOSC_4KHZ_R1-1126259447-32.txt.gz")
    assert strain.shape == (32 * RATE,) and np.isfinite(strain).all()
    freq, psd = welch(strain[: 12 * RATE], fs=RATE, nperseg=RATE, noverlap=RATE // 2)
    grid = np.fft.rfftfreq(len(strain), 1 / RATE)
    spectrum = np.fft.rfft(strain * tukey(len(strain), alpha=0.125))
    white = spectrum / np.sqrt(np.interp(grid, freq, psd))
    white[(grid < 35) | (grid > 350)] = 0
    return np.fft.irfft(white)


def timing(h: np.ndarray, l: np.ndarray, center: float) -> dict:
    """Compare H(t+lag) to -L(t), using a fixed L window for every candidate lag."""
    start, stop = round((center - 0.15) * RATE), round((center + 0.05) * RATE)
    fixed = -l[start:stop]
    fixed = fixed - fixed.mean()
    shifts = np.stack([h[start + i : stop + i] for i in LAGS])
    shifts -= shifts.mean(axis=1, keepdims=True)
    correlations = shifts @ fixed / (np.linalg.norm(shifts, axis=1) * np.linalg.norm(fixed))
    peak = int(np.argmax(correlations))
    lag = LAGS[peak]
    delay = lag * 1000 / RATE
    return {
        "samples": lag,
        "ms": round(delay, 5),
        "correlation": round(float(correlations[peak]), 5),
        "near_published": abs(delay - TARGET_MS) <= SCALE_TOLERANCE_MS,
    }


def evaluate(directory: Path) -> dict:
    """Compare the event with transformed and off-event windows."""
    h, l = filtered(directory, "H"), filtered(directory, "L")
    original = timing(h, l, EVENT)
    changes = {"original": original, "swap": timing(l, h, EVENT)}
    shifts = (-8, -4, 4, 8)
    for i in shifts:
        changes[f"shift_{i}"] = timing(np.roll(h, i), l, EVENT)
    control = [timing(h, l, float(t)) for t in range(17, 30)]
    changes["off_event"] = {
        "windows": len(control),
        "near_published": sum(x["near_published"] for x in control),
        "max_correlation": max(x["correlation"] for x in control),
    }
    changes["correct_shift_responses"] = sum(changes[f"shift_{i}"]["samples"] == original["samples"] + i for i in shifts)
    changes["fixed_shift_responses"] = sum(round(TARGET_MS * RATE / 1000) == original["samples"] + i for i in shifts)
    changes["copied_within_1ms"] = sum(
        abs(TARGET_MS - (original["samples"] + i) * 1000 / RATE) <= SCALE_TOLERANCE_MS for i in shifts
    )
    return changes
