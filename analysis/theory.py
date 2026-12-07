"""Theoretical validation of the spectral bias of real-pole selective SSMs.

This script establishes, without training anything, the claim the rest of the
paper rests on: a selective SSM with a real diagonal state matrix is a one-pole
low-pass filter whose cutoff frequency and memory length are the same number,
so it cannot be given long memory without also being made blind to seasonal
frequencies. It then shows that complex poles break that coupling, and that the
decoupled discretization is needed to keep a resonance in place once ``Delta``
becomes input-dependent.

Five measurements are produced:

  M1  memory/bandwidth coupling for real poles, as a swept table
  M2  attenuation at real seasonal frequencies at a memory length long enough
      to span the 96-step lookback
  M3  resonance drift under entangled versus decoupled discretization
  M4  agreement between the closed-form response and the implemented layer
  M5  band energy shares of the four datasets, which motivate the band grid

Run with ``python -m analysis.theory``. Results land in
``results/theory/theory.json`` and the figure in ``figures/fig2_frequency_response.png``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from src.config import load_config
from src.data.dataset import load_train_series
from src.layers.brs6 import BandResonantSSM
from src.metrics import spectral_energy_profile

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "theory"
FIG_DIR = ROOT / "figures"

# A 96-step lookback is the protocol used throughout the paper, so a layer that
# is meant to use all of it needs an effective memory of that order.
LOOKBACK = 96
# Seasonal periods that actually occur in the benchmark datasets, in samples.
SEASONS = {
    "daily (ETTh1, 24 steps)": 24,
    "half-daily (ETTh1, 12 steps)": 12,
    "daily (ETTm1, 96 steps)": 96,
    "daily (Weather, 144 steps)": 144,
}


def one_pole_response(radius: float, theta: np.ndarray) -> np.ndarray:
    """Magnitude of ``1 / (1 - r e^{-j theta})``, the real-pole kernel's response."""
    return 1.0 / np.sqrt(1.0 - 2.0 * radius * np.cos(theta) + radius**2)


def cutoff_frequency(radius: float) -> float:
    """Angular frequency where a real one-pole filter is 3 dB below its DC gain.

    Solving ``|H(theta_c)| / |H(0)| = 1/sqrt(2)`` for a pole at ``+r`` gives a
    closed form, and the point of the exercise is that the answer depends on
    ``r`` alone -- the very same number that fixes the memory length.
    """
    cos_c = (1.0 + radius**2 - 2.0 * (1.0 - radius) ** 2) / (2.0 * radius)
    if cos_c <= -1.0:
        return math.pi
    if cos_c >= 1.0:
        return 0.0
    return float(np.arccos(cos_c))


def memory_length(radius: float) -> float:
    """Samples until the impulse response has decayed to ``1/e``."""
    return float(-1.0 / np.log(radius))


def m1_memory_bandwidth_coupling() -> dict:
    """Sweep the single real-pole parameter and watch memory and cutoff move together."""
    rows = []
    for decay_rate in [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005]:
        radius = math.exp(-decay_rate)  # r = exp(-Delta * alpha)
        tau = memory_length(radius)
        theta_c = cutoff_frequency(radius)
        rows.append(
            {
                "delta_alpha": decay_rate,
                "pole_radius": radius,
                "memory_samples": tau,
                "cutoff_rad_per_sample": theta_c,
                "shortest_period_passed": float(2 * math.pi / theta_c) if theta_c > 0 else math.inf,
                # If the two quantities were independent this product would vary.
                "tau_times_cutoff": tau * theta_c,
            }
        )
    products = [r["tau_times_cutoff"] for r in rows]
    return {
        "rows": rows,
        # A near-constant product across a 100x sweep of the decay rate is the
        # coupling: you buy memory and pay for it in bandwidth, one for one.
        "product_mean": float(np.mean(products)),
        "product_relative_spread": float(np.std(products) / np.mean(products)),
    }


def m2_seasonal_attenuation() -> dict:
    """How much a real pole with lookback-length memory attenuates each season."""
    # Memory of one lookback: r chosen so that 1/e decay takes LOOKBACK samples.
    radius = math.exp(-1.0 / LOOKBACK)
    dc_gain = one_pole_response(radius, np.array([0.0]))[0]

    out = {}
    for name, period in SEASONS.items():
        theta = 2.0 * math.pi / period
        gain = one_pole_response(radius, np.array([theta]))[0]
        out[name] = {
            "period_samples": period,
            "theta_rad_per_sample": float(theta),
            "gain_relative_to_dc": float(gain / dc_gain),
            "attenuation_db": float(20.0 * np.log10(gain / dc_gain)),
        }
    return {
        "pole_radius": radius,
        "memory_samples": memory_length(radius),
        "cutoff_rad_per_sample": cutoff_frequency(radius),
        "seasons": out,
    }


def m3_resonance_drift(seed: int = 2021) -> dict:
    """Track the resonant peak as ``Delta`` varies, with and without decoupling.

    In a selective SSM ``Delta`` is a function of the input, so it differs from
    token to token and from batch to batch. Under the textbook zero-order hold
    the discrete resonance sits at ``Delta * omega``, which means the frequency a
    branch is tuned to moves whenever the selection mechanism changes its mind.
    """
    torch.manual_seed(seed)
    theta = torch.linspace(1e-3, math.pi, 2048)
    centre = torch.tensor(1.0 / 24.0)  # a daily cycle at hourly sampling
    target = float(2 * math.pi * centre)

    # The range softplus(dt_proj(.)) actually occupies at initialisation.
    deltas = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    out: dict[str, list] = {"target_rad_per_sample": target}

    for decouple in (True, False):
        layer = BandResonantSSM(
            d_inner=8, d_state=1, complex_poles=True,
            decouple_delta=decouple, lock_resonance=True,
        )
        peaks = []
        for delta in deltas:
            response = layer.frequency_response(theta, dt=delta, band_centre=centre)
            peak = float(theta[int(torch.argmax(response))])
            peaks.append({"delta": delta, "peak_rad_per_sample": peak})
        located = [p["peak_rad_per_sample"] for p in peaks]
        key = "decoupled" if decouple else "entangled"
        out[key] = {
            "peaks": peaks,
            "peak_spread_rad": float(np.max(located) - np.min(located)),
            # Mean absolute error between where the branch should resonate and
            # where it does, as a fraction of the intended frequency.
            "mean_relative_error": float(np.mean(np.abs(np.array(located) - target)) / target),
        }
    return out


class _ConstantSelection(torch.nn.Module):
    """Freezes a selective SSM's input-dependent terms so the layer becomes LTI.

    A selective SSM has no transfer function: ``Delta``, ``B`` and ``C`` are
    functions of the input, so feeding it an impulse produces an output that is
    identically zero after the first step (``C_t = W_c x_t`` and ``x_t = 0``).
    Pinning the three projections to constants recovers a genuine linear
    time-invariant system, which is the only setting in which measuring a
    frequency response empirically is meaningful -- and it is a fair check,
    because the pole geometry under test is untouched.
    """

    def __init__(self, dt_rank: int, d_state: int, c_width: int, delta: float):
        super().__init__()
        self.dt_rank, self.d_state, self.c_width = dt_rank, d_state, c_width
        self.delta = delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        width = self.dt_rank + self.d_state + self.c_width
        out = torch.zeros(batch, length, width, dtype=x.dtype, device=x.device)
        out[..., self.dt_rank : self.dt_rank + self.d_state] = 1.0  # B = 1
        out[..., self.dt_rank + self.d_state :] = 1.0  # C = 1 (real part and imag)
        return out


def _empirical_response(
    layer: BandResonantSSM, delta: float, centre: torch.Tensor | None, length: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """Measure |H| by driving the LTI-frozen layer with an impulse."""
    c_width = 2 * layer.d_state if layer.complex_poles else layer.d_state
    layer.x_proj = _ConstantSelection(layer.dt_rank, layer.d_state, c_width, delta)
    # Pin Delta: softplus(b) = delta  =>  b = log(exp(delta) - 1).
    with torch.no_grad():
        layer.dt_proj.weight.zero_()
        layer.dt_proj.bias.fill_(math.log(math.expm1(delta)))
        layer.d_skip.zero_()  # the skip path is a feed-through, not part of H

    impulse = torch.zeros(1, length, layer.d_inner)
    impulse[0, 0, :] = 1.0
    with torch.no_grad():
        y = layer(impulse, band_centre=centre, band_width=0.05)
    kernel = y[0, :, 0].numpy()
    spectrum = np.abs(np.fft.rfft(kernel))
    freqs = np.fft.rfftfreq(length) * 2 * math.pi
    return freqs, spectrum


def m4_analytic_matches_implementation(seed: int = 2021) -> dict:
    """Cross-check the closed-form response against the implemented recurrence."""
    torch.manual_seed(seed)
    delta, centre = 0.05, torch.tensor(1.0 / 12.0)
    out = {}
    for name, kwargs in {
        "real_pole": dict(complex_poles=False, lock_resonance=False),
        "complex_decoupled": dict(complex_poles=True, decouple_delta=True, lock_resonance=True),
    }.items():
        layer = BandResonantSSM(d_inner=4, d_state=2, **kwargs)
        band = centre if kwargs.get("lock_resonance") else None
        analytic = layer.frequency_response(
            torch.tensor(np.fft.rfftfreq(512) * 2 * math.pi, dtype=torch.float32),
            dt=delta, band_centre=band,
        ).numpy()
        _, empirical = _empirical_response(layer, delta, band)
        # Scale is irrelevant: the shape of the response is the claim.
        a = analytic[1:] / np.max(analytic[1:])
        e = empirical[1:] / np.max(empirical[1:])
        out[name] = {"pearson_r": float(np.corrcoef(a, e)[0, 1])}
    return out


def m5_dataset_band_energy() -> dict:
    """Share of signal energy in each PBSE band, per dataset."""
    bands = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0)]
    names = ["trend", "low", "mid", "high"]
    out = {}
    for dataset in ["etth1", "ettm1", "weather", "electricity"]:
        try:
            cfg = load_config(dataset=dataset, model="famamba", pred_len=96, seed=2021)
            series = load_train_series(cfg)
        except FileNotFoundError:
            continue
        # Standardise per channel first, or the largest-variance channel dominates.
        series = (series - series.mean(axis=0)) / (series.std(axis=0) + 1e-8)
        # spectral_energy_profile reads time from axis 1, so lay the channels out
        # as independent items: (channels, time, 1).
        tensor = torch.tensor(series.T[:, :, None].copy(), dtype=torch.float32)
        profile = spectral_energy_profile(tensor, bands)
        out[dataset] = dict(zip(names, (float(v) for v in profile)))
    return out


def make_figure(payload: dict) -> Path:
    """Figure 2: the spectral argument, in four panels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .style import PAGE_WIDTH

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Two by two, at the width the manuscript actually inserts: four panels in
    # a row get scaled to a quarter of the page and their labels with them.
    fig, grid = plt.subplots(2, 2, figsize=(PAGE_WIDTH, 5.6))
    axes = grid.ravel()
    theta = np.linspace(1e-3, np.pi, 1024)

    # (a) Real poles at three memory lengths: always low-pass, never a peak.
    ax = axes[0]
    for tau, style in [(8, ":"), (32, "--"), (96, "-")]:
        radius = math.exp(-1.0 / tau)
        mag = one_pole_response(radius, theta)
        ax.plot(theta, 20 * np.log10(mag / mag[0]), style, color="#b2182b",
                label=rf"$\tau={tau}$")
    ax.axvline(2 * np.pi / 24, color="0.4", lw=0.8)
    ax.text(2 * np.pi / 24 * 1.1, -34, "daily", fontsize=8, color="0.3")
    ax.set_title("(a) Real pole: longer memory,\nmore seasonal attenuation", fontsize=9)
    ax.set_xlabel(r"$\theta$ (rad/sample)"); ax.set_ylabel("gain (dB, rel. DC)")
    ax.set_ylim(-40, 3); ax.legend(fontsize=7.5, frameon=False)

    # (b) The same memory lengths with a complex pole tuned to the daily cycle.
    ax = axes[1]
    omega = 2 * np.pi / 24
    for tau, style in [(8, ":"), (32, "--"), (96, "-")]:
        radius = math.exp(-1.0 / tau)
        mag = (one_pole_response(radius, theta - omega)
               + one_pole_response(radius, theta + omega))
        ax.plot(theta, 20 * np.log10(mag / mag.max()), style, color="#2166ac",
                label=rf"$\tau={tau}$")
    ax.axvline(omega, color="0.4", lw=0.8)
    ax.set_title("(b) Complex pole: the peak stays at\nthe band, memory only sharpens it",
                 fontsize=9)
    ax.set_xlabel(r"$\theta$ (rad/sample)"); ax.set_ylim(-40, 3)
    ax.set_ylabel("gain (dB, rel. peak)")
    ax.legend(fontsize=7.5, frameon=False)

    # (c) The coupling itself: cutoff versus memory for the real pole.
    ax = axes[2]
    rows = payload["M1_memory_bandwidth_coupling"]["rows"]
    taus = [r["memory_samples"] for r in rows]
    cuts = [r["cutoff_rad_per_sample"] for r in rows]
    ax.loglog(taus, cuts, "o-", color="#b2182b", label="real pole")
    ax.loglog(taus, [2 * np.pi / 24] * len(taus), "--", color="#2166ac",
              label="complex pole (daily)")
    ax.set_title("(c) Real poles trade memory\nagainst bandwidth one for one", fontsize=9)
    ax.set_xlabel(r"memory $\tau$ (samples)")
    ax.set_ylabel("passband edge (rad/sample)")
    ax.legend(fontsize=7.5, frameon=False)

    # (d) Resonance drift when Delta multiplies the rotation as well as the decay.
    ax = axes[3]
    drift = payload["M3_resonance_drift"]
    target = drift["target_rad_per_sample"]
    for key, colour, label in [("decoupled", "#2166ac", "decoupled (ours)"),
                               ("entangled", "#b2182b", r"entangled ZOH")]:
        xs = [p["delta"] for p in drift[key]["peaks"]]
        ys = [p["peak_rad_per_sample"] for p in drift[key]["peaks"]]
        ax.semilogx(xs, ys, "o-", color=colour, label=label)
    ax.axhline(target, color="0.4", lw=0.8, ls=":")
    ax.text(0.006, target * 0.80, "intended band", fontsize=8, color="0.3")
    ax.set_title("(d) With entangled ZOH the resonance\n"
                 r"drifts as $\Delta$ changes", fontsize=9)
    ax.set_xlabel(r"$\Delta$"); ax.set_ylabel("peak (rad/sample)")
    ax.set_ylim(-0.02, target * 1.45)
    ax.legend(fontsize=7.5, frameon=False, loc="center right")

    for ax in axes:
        ax.tick_params(labelsize=8.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    path = FIG_DIR / "fig2_frequency_response.png"
    fig.savefig(path, dpi=400)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return path


def main() -> None:
    payload = {
        "M1_memory_bandwidth_coupling": m1_memory_bandwidth_coupling(),
        "M2_seasonal_attenuation": m2_seasonal_attenuation(),
        "M3_resonance_drift": m3_resonance_drift(),
        "M4_analytic_vs_implementation": m4_analytic_matches_implementation(),
        "M5_dataset_band_energy": m5_dataset_band_energy(),
        "lookback": LOOKBACK,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "theory.json").write_text(json.dumps(payload, indent=2))

    m1 = payload["M1_memory_bandwidth_coupling"]
    m2 = payload["M2_seasonal_attenuation"]
    m3 = payload["M3_resonance_drift"]
    print("M1  tau * theta_c over a 100x sweep of the decay rate:")
    print(f"      mean {m1['product_mean']:.4f}, relative spread "
          f"{m1['product_relative_spread']:.2%}")
    print(f"M2  real pole with {m2['memory_samples']:.0f}-sample memory "
          f"(cutoff {m2['cutoff_rad_per_sample']:.4f} rad/sample):")
    for name, info in m2["seasons"].items():
        print(f"      {name:<30s} {info['attenuation_db']:7.2f} dB")
    print("M3  resonance placement error, mean over Delta in [0.005, 0.2]:")
    for key in ("decoupled", "entangled"):
        print(f"      {key:<12s} {m3[key]['mean_relative_error']:7.2%}  "
              f"(spread {m3[key]['peak_spread_rad']:.4f} rad)")
    print("M4  analytic vs implemented response:")
    for key, info in payload["M4_analytic_vs_implementation"].items():
        print(f"      {key:<20s} r = {info['pearson_r']:.4f}")
    print("M5  share of energy in the high band:")
    for key, info in payload["M5_dataset_band_energy"].items():
        print(f"      {key:<14s} trend {info.get('trend', 0):.3f}  "
              f"high {info.get('high', 0):.4f}")
    print(f"\nwrote {OUT_DIR / 'theory.json'} and {make_figure(payload)}")


if __name__ == "__main__":
    main()
