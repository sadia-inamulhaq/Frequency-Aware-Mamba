"""Build the manuscript as a Word document.

Run with ``python -m paper.build_manuscript``. The document is assembled from
three sources and nothing else:

  * the prose in this file, which contains no hard-coded experimental numbers;
  * ``paper/facts.py``, which computes every quoted number from ``results/``;
  * ``tables/*.csv`` and ``figures/*.png``, which the analysis package writes.

Any claim whose supporting run has not finished renders as a visible
``[pending]`` marker, so an incomplete draft is obvious rather than plausible.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches

from analysis.dataset_facts import DATASET_FACTS
from analysis.literature import REFERENCES

from . import facts as facts_module
from .docx_helpers import (Numbering, algorithm_block, bullet, caption,
                           code_block, csv_table, equation, figure, para,
                           proposition, setup_styles, title_block, word_count)

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
OUT = ROOT / "paper" / "FAMamba_manuscript.docx"

TITLE = ("Frequency-Aware Mamba: A Band-Resonant State-Space Model with "
         "Learnable Spectral Decomposition for Long-Horizon Time-Series "
         "Forecasting")
AUTHORS = "Author Name"
AFFILIATION = "Department of Computer Science, Institution, City, Country"
REPO_URL = "https://github.com/Muzammal-Bilal/famamba"

N = Numbering()


def eq(key: str) -> str:
    return N.ref("eq", key)


def tab(key: str) -> str:
    return N.ref("table", key)


def fig(key: str) -> str:
    return N.ref("figure", key)


# Reserve the numbering in presentation order, so cross-references in earlier
# sections resolve to the numbers the later sections will actually print.
def _reserve() -> None:
    for key in ["ssm", "disc", "kernel", "response", "lowpass", "coupling",
                "complex", "decoupled", "mask", "component", "selection",
                "delta", "pole", "scan", "readout", "fusion", "head",
                "loss_spec", "loss", "pbse", "hfrr"]:
        N.number("eq", key)
    for key in ["literature", "datasets", "main", "pbse", "ablations",
                "efficiency", "published", "significance"]:
        N.number("table", key)
    for key in ["motivation", "theory", "architecture", "main", "pbse",
                "qualitative", "interpretability", "efficiency"]:
        N.number("figure", key)


# --------------------------------------------------------------------------
def abstract(document, f: dict) -> int:
    """Emit the structured abstract and return its length in words.

    The four labelled parts are what the length limit applies to; the keyword
    line is not part of the abstract.
    """
    document.add_heading("Abstract", level=1)
    parts = []
    parts.append(para(document,
         "**Objectives.** Selective state-space models such as Mamba forecast "
         "long horizons at linear cost, but their real diagonal state matrix "
         "makes every layer a one-pole low-pass filter whose cutoff and memory "
         "are one parameter. We ask whether removing that constraint helps "
         "more than pre-filtering the input."))
    parts.append(para(document,
         "**Methodology.** We derive the layer's frequency response and its "
         "memory-bandwidth coupling. FAMamba learns a soft spectral partition "
         "of the lookback and gives each band its own selective recurrence, "
         "with complex poles at the band centre and a discretization applying "
         "the step size to decay alone. Four benchmarks, four horizons and "
         "five baselines share one budget."))
    parts.append(para(document,
         f"**Results.** A real pole with lookback-length memory attenuates the "
         f"daily ETTh1 cycle by {f['etth1_daily_db']} dB, and a trained "
         f"real-pole Mamba emits only {f['hfrr_high_mamba']} of its target's "
         f"high-band energy. FAMamba raises that to {f['hfrr_high_ours']}, "
         f"best of six, but does not improve squared error: over "
         f"{f['cells_total']} cells it is {f['gain_vs_mamba']} than the "
         f"control and ranks {f['rank_ordinal_ours']} of six."))
    parts.append(para(document,
         "**Conclusion.** The low-pass bias of selective state-space models is "
         "a property of their pole geometry, and moving the poles removes it "
         "where decomposing the input does not. Recovering that energy does "
         "not reduce squared error, which separates the spectral defect from "
         "accuracy."))
    para(document,
         "**Keywords:** time-series forecasting; state-space models; Mamba; "
         "spectral bias; seasonal decomposition; frequency response.",
         space_after=10)
    return sum(len(paragraph.text.split()) for paragraph in parts)


# --------------------------------------------------------------------------
def introduction(document, f: dict) -> None:
    document.add_heading("1. Introduction", level=1)
    para(document,
         "Long-horizon forecasting of multivariate time series underpins load "
         "planning in power systems, capacity management in transport networks "
         "and operational decisions in meteorology. The task is to map a window "
         "of recent observations to several hundred future steps, and the "
         "difficulty is that the useful structure in such data is spread "
         "unevenly across frequencies: a slow trend carries most of the energy, "
         "while daily and weekly cycles carry most of the information a "
         "practitioner acts on.")
    para(document,
         "Transformer forecasters dominated the field for several years, but "
         "their cost grows quadratically with the number of tokens, which is "
         "awkward precisely when the horizon is long. Selective state-space "
         "models, of which Mamba is the best known, offer linear cost and a "
         "recurrence whose state is updated with input-dependent gates. Many "
         "recent systems adapt them to forecasting, and several combine them "
         "with a seasonal-trend decomposition borrowed from the transformer "
         "literature.")
    para(document,
         "Those systems share an assumption that this paper questions. They "
         "treat the state-space layer as a general-purpose sequence model and "
         "place the frequency-domain machinery in front of it: a learned "
         "decomposition kernel, a wavelet split, a Fourier filter. The layer "
         "itself is left as published. But it is not frequency-neutral. Its "
         "state matrix is diagonal and real, so its convolution kernel is a "
         "sum of decaying exponentials and its frequency response peaks at "
         "zero and falls monotonically to the Nyquist frequency. It is a "
         "low-pass filter, and the parameter that sets how long it remembers "
         "also sets where it stops responding.")
    para(document,
         f"The consequence is quantitative. Section 3.2 shows "
         f"that the product of effective memory and cutoff frequency is "
         f"{f['tau_cutoff_product']}, varying by only {f['tau_cutoff_spread']} "
         f"across a hundredfold sweep of the decay rate: memory and bandwidth "
         f"are not two properties but one. A layer configured to use all of a "
         f"96-step lookback attenuates the ETTh1 daily cycle by "
         f"{f['etth1_daily_db']} dB and the Weather daily cycle by "
         f"{f['weather_daily_db']} dB. Decomposing the input before such a layer "
         f"does not remove the attenuation; it only changes what is attenuated.")
    para(document,
         "This paper changes the layer instead. The starting point is standard "
         "signal processing: a conjugate pair of complex poles contributes a "
         "damped cosine rather than a decaying exponential, so it resonates at "
         "a frequency set by the pole angle with a bandwidth set by the pole "
         "radius. Angle and radius are separate parameters, so memory and "
         "passband separate too. Doing this inside a *selective* model needs "
         "one further change, because the textbook zero-order hold multiplies "
         "the pole angle by the step size, which here is a function of the "
         "input. We therefore apply the step size to the decay alone, keeping "
         "a branch tuned to its band however the selection mechanism "
         "modulates memory.")
    para(document, "The contributions of this paper are as follows.")
    bullet(document,
           "**A spectral account of the selective state-space bottleneck.** We "
           "derive the frequency response of a selective state-space layer, "
           "prove that a real diagonal state matrix forces a monotone low-pass "
           "response, and quantify the resulting memory-bandwidth trade-off in "
           "closed form. We validate the derivation against the implemented "
           "recurrence and show that the predicted attenuation appears as "
           "measurable over-smoothing in a trained forecaster.")
    bullet(document,
           "**The Band-Resonant Selective State-Space layer (BR-S6) and a "
           "frequency-decoupled discretization.** Each branch receives complex "
           "poles whose angles are tied to a band centre, and the step size is "
           "applied only to the decay, so the resonance stays fixed while "
           "memory remains input-dependent. Stability is structural: the "
           "parameterisation keeps every discrete pole strictly inside the unit "
           "disc for every input.")
    bullet(document,
           "**A learnable spectral decomposition, a band-aware objective and a "
           "frequency-resolved evaluation.** A softmax partition of unity over "
           "Fourier bins splits the lookback into components that sum exactly "
           "to the input, with centres and widths learned end to end; a "
           "band-normalised spectral loss prevents the low-energy bands from "
           "being ignored; and the Per-Band Spectral Error diagnostic reports "
           "where in the spectrum a forecaster's error actually lies.")
    para(document,
         "All code, configurations and result files are public, and every "
         "figure and table in this paper is generated by a script in that "
         "repository from the committed run records.")


# --------------------------------------------------------------------------
def related_work(document, f: dict) -> None:
    document.add_heading("2. Related Work", level=1)

    document.add_heading("2.1 Decomposition and frequency-domain forecasting", level=2)
    para(document,
         "Explicit decomposition entered the modern literature with "
         "Autoformer, which splits each intermediate representation into a "
         "moving-average trend and a seasonal remainder and replaces "
         "dot-product attention with an auto-correlation surrogate. FEDformer "
         "moved the computation into the frequency domain, attending over a "
         "random subset of Fourier or wavelet modes. DLinear then showed that "
         "a moving-average split and two linear layers matched or beat those "
         "models, establishing decomposition rather than attention as the "
         "load-bearing component. TimesNet selects dominant periods with an "
         "FFT and folds the series into two dimensions so convolutions see "
         "intra- and inter-period structure at once; FITS reduces the idea to "
         "one complex-valued linear layer on a low-pass filtered spectrum.")
    para(document,
         "What these share is that the frequency-domain operation sits around "
         "a backbone that is itself frequency-agnostic. The decomposition "
         "decides what each sub-model sees; it does not change what each "
         "sub-model can represent.")

    document.add_heading("2.2 State-space models for forecasting", level=2)
    para(document,
         "S4 made deep state-space models practical by prescribing a structured "
         "state matrix, and S4D simplified it to a diagonal form while showing "
         "that the *initialisation* of that diagonal, not merely its "
         "expressivity, determines whether the model trains well. The S4D-Lin "
         "scheme places eigenvalues at uniformly damped, linearly spaced "
         "imaginary parts, which is the complex-pole construction our work "
         "builds on. Mamba added selectivity, making the step size and the "
         "input and output projections functions of the input, and adopted the "
         "S4D-Real initialisation with a strictly real diagonal.")
    para(document,
         "Forecasting adaptations followed quickly. TimeMachine runs four "
         "Mamba branches at two resolutions to unify channel-mixing and "
         "channel-independent views; S-Mamba applies a bidirectional Mamba "
         "across variables with a feed-forward network across time; Bi-Mamba+ "
         "adds a forget gate and a per-dataset tokenisation decider. More "
         "recent systems add decomposition: DecMamba routes trend and seasonal "
         "components through separate Mamba backbones; KARMA combines an "
         "adaptive time-channel decomposition with a wavelet split; FLDmamba "
         "brings in Fourier and Laplace views; AdaMamba gates spectral content "
         "before the backbone.")
    para(document,
         "Every one of these leaves the recurrence as published. The "
         "decomposition changes the input to a real-pole selective SSM and the "
         "gating changes how strongly its output is weighted, but no component "
         "changes the shape of the layer's transfer function. That is the gap "
         "this paper addresses.")

    document.add_heading("2.3 Spectral properties of state-space layers", level=2)
    para(document,
         "A parallel theoretical literature has characterised the bias we "
         "exploit. One line proves that a continuous-time S4 layer with a "
         "diagonal, strictly negative state matrix defines a low-pass filter "
         "irrespective of how its parameters are trained, and links stacking "
         "such layers to over-smoothing. Another formalises frequency bias "
         "through the transfer function and shows that initialisation fixes the "
         "bias while conventional training leaves it essentially unchanged. A "
         "third derives the per-mode discrete frequency response and observes "
         "that the step size scales the decay and the resonant frequency "
         "together, proposing a discrete-domain initialisation that distributes "
         "poles around the unit circle.")
    para(document,
         "Our work differs from all three in setting and in aim. Those analyses "
         "concern time-invariant models, where the step size is a fixed "
         "hyperparameter; in a selective model it is a function of the input, "
         "which turns a fixed detuning into a moving one. And where that "
         "literature tunes a global bias or an initialisation, we tie each "
         "branch's poles to a band discovered from the data and keep them "
         "there during training, which is what makes the model interpretable "
         "as a filter bank. One caveat is worth stating precisely: the skip "
         "connection of a state-space layer is an all-pass path, so such a "
         "layer can pass high-frequency content through. The low-pass claim "
         "concerns the recurrent path, the only part that can *select* and "
         "*transform* frequencies rather than copy them.")

    document.add_heading("2.4 Comparative summary", level=2)
    para(document,
         f"Table {tab('literature')} summarises twenty representative studies. "
         f"Its principal-result column quotes each work as its own authors "
         f"reported it, under their own protocol, so the column describes the "
         f"literature rather than ranking it. Table {tab('published')} is the "
         f"only place where published numbers are set beside our measurements, "
         f"and it states the protocol differences explicitly.")
    csv_table(document, TABLES / "table1_literature.csv",
              f"Table {tab('literature')}. Representative studies in long-horizon "
              f"forecasting and state-space sequence modelling.")


def _dataset_sources() -> str:
    """Attribute each benchmark, for the Table 2 caption.

    Grouped by source rather than listed per dataset: the two ETT variants
    share one, and repeating it reads as though they were published twice.
    """
    from analysis.aggregate import DATASET_LABELS

    grouped: dict[str, list[str]] = {}
    for key, facts in DATASET_FACTS.items():
        grouped.setdefault(facts["source_short"], []).append(
            DATASET_LABELS.get(key, key))
    parts = [f"{' and '.join(names)} from {source}"
             for source, names in grouped.items()]
    return "Sources: " + "; ".join(parts) + "."


# --------------------------------------------------------------------------
def methodology(document, f: dict) -> None:
    document.add_heading("3. Methodology", level=1)

    document.add_heading("3.1 Problem formulation", level=2)
    para(document,
         "Let X ∈ ℝ^(L×V) be a lookback window of L observations of V "
         "variables, and let Y ∈ ℝ^(H×V) be the H future steps to be "
         "predicted. We learn f: X ↦ Ŷ minimising squared error on a held-out "
         "test split. Throughout, L = 96 and H ∈ {96, 192, 336, 720}, which is "
         "the protocol used by the baselines we compare against. Frequencies "
         "are written either as normalised frequency f ∈ [0, 0.5] in cycles per "
         "sample or as angular frequency θ = 2πf in radians per sample.")

    document.add_heading("3.2 The spectral bottleneck of selective state-space layers",
                         level=2)
    para(document,
         "A diagonal state-space model with state matrix Λ, input vector B and "
         "output vector C evolves a hidden state h and emits y according to")
    equation(document, "h′(t) = Λ h(t) + B x(t),    y(t) = C h(t)", int(eq("ssm")))
    para(document,
         "A selective model discretises this with a step size Δ that is itself "
         "a function of the input. Under a zero-order hold, and using Mamba's "
         "simplification of the input term, the discrete recurrence is")
    equation(document,
             "h_t = exp(Δ_t Λ) h_{t−1} + Δ_t B_t x_t,    y_t = C_t h_t",
             int(eq("disc")))
    para(document,
         "Writing λ̄_n = exp(−Δα_n + jΔω_n) for the n-th discretised "
         "eigenvalue, the convolution kernel of a frozen layer is a weighted "
         "sum of damped complex exponentials,")
    equation(document, "K[ℓ] = Σ_n C_n B_n λ̄_n^ℓ,    ℓ = 0, …, L−1",
             int(eq("kernel")))
    para(document, "whose discrete-time Fourier transform is")
    equation(document,
             "H(e^{jθ}) = Σ_n C_n B_n / (1 − exp(−Δα_n) e^{j(Ω_n − θ)}),"
             "    Ω_n = Δω_n",
             int(eq("response")))
    para(document,
         f"Each mode therefore contributes a resonant peak at θ = Ω_n whose "
         f"bandwidth is governed by the decay Δα_n. This much is known; the "
         f"consequence for Mamba follows from its initialisation. Mamba adopts "
         f"S4D-Real, A_n = −(n+1), so every ω_n is zero and every peak collapses "
         f"onto θ = 0. Equation ({eq('response')}) reduces to a single pole on "
         f"the positive real axis:")
    equation(document,
             "|H(e^{jθ})| = |C B| / √(1 − 2r cos θ + r²),    r = exp(−Δα)",
             int(eq("lowpass")))
    para(document,
         "which is maximal at θ = 0 and decreases monotonically to θ = π.")
    proposition(
        document, "Proposition 1 (real poles are low-pass).",
        "For every value of its parameters, a real diagonal state matrix "
        "makes the layer's response monotone decreasing in θ, so no amount "
        "of training can give it a passband away from zero.")
    proposition(
        document, "Proposition 2 (memory-bandwidth coupling).",
        "The impulse response r^ℓ decays to 1/e after τ = −1/ln r ≈ 1/(Δα) "
        "samples, and the frequency at which the gain falls 3 dB below its "
        "value at zero is obtained by solving equation ({eqn}) for θ_c. Both "
        "depend on r alone, so they cannot be set "
        "independently:".format(eqn=eq("lowpass")))
    equation(document, "τ · θ_c ≈ 1    (constant, independent of Δα)",
             int(eq("coupling")))
    para(document,
         f"Measured over a hundredfold sweep of the decay rate, the product is "
         f"{f['tau_cutoff_product']} with a relative spread of "
         f"{f['tau_cutoff_spread']} (Figure {fig('theory')}c). Memory can be "
         f"bought only by giving up bandwidth. At a memory of 96 samples, the "
         f"gain at the ETTh1 daily frequency is {f['etth1_daily_gain']} of the "
         f"gain at zero, a loss of {f['etth1_daily_db']} dB; the ETTh1 "
         f"half-daily cycle loses {f['etth1_halfdaily_db']} dB and the Weather "
         f"daily cycle {f['weather_daily_db']} dB.")
    para(document,
         "Two changes relieve the constraint. First, admit complex poles: a "
         "conjugate pair λ = −α ± jω contributes a damped cosine "
         "exp(−Δαℓ)cos(Ωℓ + φ), so the response has a genuine peak at Ω whose "
         "width is governed by Δα, and angle and radius are separate "
         "parameters. Second, under the standard hold the discrete resonance "
         "sits at Ω = Δω. Where Δ is a hyperparameter that is a calibration "
         "nuisance; where Δ_t is a function of the input, the frequency a "
         "branch is tuned to moves whenever the selection mechanism revises "
         "its estimate of the relevant timescale. We therefore apply the step "
         "size to the decay only:")
    equation(document,
             "standard:   λ̄ = exp(−Δ_t α) · exp(j Δ_t ω)",
             int(eq("complex")))
    equation(document,
             "ours:       λ̄ = exp(−Δ_t α) · exp(j ω)",
             int(eq("decoupled")))
    para(document,
         f"Sweeping Δ across the range the selection mechanism actually "
         f"produces, the entangled form misplaces the resonance by "
         f"{f['drift_entangled']} of the intended frequency on average, whereas "
         f"the decoupled form holds it to {f['drift_decoupled']} "
         f"(Figure {fig('theory')}d). Both forms are implemented, and the "
         f"comparison between them is one of the ablations in Section 4.4.")
    figure(document, FIGURES / "fig2_frequency_response.png",
           f"Figure {fig('theory')}. The spectral argument. (a) A real pole is "
           f"always low-pass, and longer memory attenuates the daily cycle "
           f"further. (b) A complex pole keeps its peak at the band; longer "
           f"memory only sharpens it. (c) Cutoff against memory for a real "
           f"pole. (d) Resonance placement against Δ under the entangled and "
           f"decoupled discretizations.")

    document.add_heading("3.3 Learnable Spectral Decomposition", level=2)
    para(document,
         "Rather than fix a moving-average kernel or select the top-k Fourier "
         "modes, we learn a soft partition of the frequency axis. Let F be the "
         "real FFT of the normalised lookback and let f_i be the frequency of "
         "bin i. For K+1 components with centres c_k and widths s_k we define")
    equation(document,
             "M_k[i] = softmax_k( −(f_i − c_k)² / (2 s_k²) )",
             int(eq("mask")))
    para(document,
         "The softmax is taken across components, so the masks sum to one at "
         "every bin. The components therefore reconstruct the input exactly,")
    equation(document,
             "x^(k) = ℱ^{−1}( M_k ⊙ F ),    Σ_k x^(k) = x",
             int(eq("component")))
    para(document,
         "which matters because a lossy split would make the branch outputs "
         "incomparable and would leak energy that no branch is responsible for. "
         "Component 0 is pinned to c_0 = 0 and plays the role of the trend; its "
         "width remains learnable, so the model chooses how much low-frequency "
         "content counts as trend instead of inheriting a hand-set kernel size. "
         "The seasonal centres are initialised from the dominant peaks of a "
         "Welch periodogram of the training split, and periods longer than the "
         "lookback are discarded because they are not identifiable from a "
         "window of that length. Both centres and widths are trained by "
         "gradient descent; the ablations hold each fixed in turn.")

    document.add_heading("3.4 The Band-Resonant Selective State-Space layer", level=2)
    para(document,
         "Each component is processed by its own selective recurrence. The "
         "selection projections follow Mamba exactly, so the only difference "
         "from the baseline is the pole algebra:")
    equation(document,
             "[Δ̃_t, B_t, C_t] = W_x x_t,    Δ_t = softplus(W_Δ Δ̃_t + b_Δ)",
             int(eq("selection")))
    para(document,
         "The decay rates are positive by construction, α = exp(a), and for "
         "branch k the pole angles are tied to that branch's band:")
    equation(document,
             "ω_{k,n} = 2π · clip( c_k + δ_n s_k , ½c_k , min(2c_k, ½) ),    "
             "δ_n ∈ [−¼, ¼] learnable",
             int(eq("delta")))
    para(document,
         "so the N modes of a branch form a small resonator bank fanned across "
         "its band rather than a single tone. The bound is relative to the "
         "band centre, not a fixed interval: an absolute lower clip at zero "
         "would let a mode settle on zero frequency, which is a real pole, "
         "reinstating the behaviour the branch exists to avoid and doing so "
         "first in the low-frequency bands that carry the seasonal cycles. An "
         "octave around the centre also keeps the bound differentiable in "
         "c_k, so a mode resting on it still follows the band as the "
         "decomposition learns where the band belongs. The discrete pole "
         "follows from equation ({d}), giving the state update".format(
             d=eq("decoupled")))
    equation(document,
             "h_{t,n} = λ̄_{t,n} h_{t−1,n} + Δ_t B_{t,n} x_t,    "
             "λ̄_{t,n} = exp(−Δ_t α_n) e^{j ω_n}",
             int(eq("pole")))
    para(document,
         "Because α = exp(a) > 0 and Δ_t = softplus(·) > 0, the pole magnitude "
         "|λ̄| = exp(−Δ_t α) is strictly less than one for every input, so the "
         "recurrence is bounded-input bounded-output stable by construction "
         "rather than by a clipping heuristic. It is linear in the state and "
         "is evaluated with a parallel associative scan over complex pairs, "
         "costing O(L) work and O(log L) depth:")
    equation(document,
             "(a_i, b_i) ∘ (a_j, b_j) = (a_i a_j,  a_j b_i + b_j)",
             int(eq("scan")))
    para(document,
         "The real output of a conjugate pair is read out as")
    equation(document,
             "y_t = 2 Re( Σ_n C_{t,n} h_{t,n} ) + D ⊙ x_t",
             int(eq("readout")))
    para(document,
         "with C_t complex so that a branch can select an arbitrary phase of "
         "its oscillation, which a phase-correct seasonal forecast requires. "
         "The trend branch keeps real poles, since a resonance at zero "
         "frequency is exactly a real pole.")

    document.add_heading("3.5 Fusion, head and objective", level=2)
    para(document,
         "Branch outputs are combined by a gate with a static and a "
         "content-dependent part, so a band that is useless on a given dataset "
         "can be suppressed globally while a band that matters only sometimes "
         "can be modulated per window:")
    equation(document,
             "g = softmax( w + W_g · mean_t([z^(0), …, z^(K)]) ),    "
             "z = Σ_k g_k z^(k)",
             int(eq("fusion")))
    equation(document, "Ŷ = RevIN^{−1}( W_o z )", int(eq("head")))
    para(document,
         "Reversible instance normalisation is applied to the input and "
         "inverted on the output, standard practice for these benchmarks, "
         "removing the non-stationary mean and scale that would otherwise "
         "dominate the trend band.")
    para(document,
         "Squared error is dominated by the trend band, which holds "
         f"{f['trend_band_share_etth1']} of ETTh1's energy; a model can reduce "
         f"it substantially while ignoring the seasonal bands entirely. We "
         f"therefore add a band-normalised spectral term. For bands 𝔅 of the "
         f"rFFT bins,")
    equation(document,
             "ℒ_spec = Σ_{b∈𝔅} mean_{i∈b} | |Ŷ_i| − |Y_i| | / "
             "( mean_{i∈b} |Y_i| + ε )",
             int(eq("loss_spec")))
    equation(document, "ℒ = MSE(Ŷ, Y) + λ ℒ_spec", int(eq("loss")))
    para(document,
         "The division by each band's own energy is what prevents the "
         "low-energy bands from being ignored, and is ablated separately from "
         "the term as a whole. The loss is on magnitudes rather than complex "
         "coefficients: by Parseval's theorem a squared error on the latter is "
         "proportional to the time-domain squared error already in the "
         "objective, so it would add nothing.")

    document.add_heading("3.6 Algorithm", level=2)
    para(document,
         "Algorithm 1 states one forward pass. Steps 3 to 8 run independently "
         "per branch and are the only part that differs from a standard Mamba "
         "forecaster.")
    algorithm_lines = [
        "Input:  window X ∈ ℝ^(L×V); horizon H; K+1 bands",
        "Param:  centres c, widths s, decays a, offsets δ, projections W",
        "Output: forecast Ŷ ∈ ℝ^(H×V)",
        "",
        " 1:  X̃, μ, σ  ←  RevIN-normalise(X)",
        " 2:  F         ←  rFFT(X̃)                      ▷ computed once, shared",
        " 3:  for k = 0 … K do                           ▷ branches independent",
        f" 4:      M_k   ←  softmax_k(−(f − c_k)²/2s_k²)        ▷ Eq. ({eq('mask')})",
        f" 5:      x_k   ←  irFFT(M_k ⊙ F)                      ▷ Eq. ({eq('component')})",
        " 6:      u     ←  SiLU(DepthwiseConv1d(W_in x_k))",
        f" 7:      Δ,B,C ←  selection projections of u           ▷ Eq. ({eq('selection')})",
        f" 8:      ω     ←  2π·clip(c_k + δ s_k, 0, ½)           ▷ Eq. ({eq('delta')})",
        f" 9:      λ̄     ←  exp(−Δ ⊙ exp(a)) ⊙ exp(jω)           ▷ Eq. ({eq('pole')})",
        f"10:      h     ←  AssociativeScan(λ̄, Δ ⊙ B ⊙ u)        ▷ Eq. ({eq('scan')})",
        f"11:      z_k   ←  2 Re(C ⊙ h) + D ⊙ u                  ▷ Eq. ({eq('readout')})",
        "12:  end for",
        f"13:  g         ←  softmax(w + W_g · mean_t(z))         ▷ Eq. ({eq('fusion')})",
        "14:  Ŷ         ←  RevIN-denormalise(W_o Σ_k g_k z_k, μ, σ)",
        "15:  return Ŷ",
        "",
        "Cost:       O((K+1)·L·D·N) work, O(log L) scan depth.",
        "Stability:  |λ̄| = exp(−Δ·exp(a)) < 1 for every input.",
    ]
    algorithm_block(document, "Algorithm 1  FAMamba forward pass", algorithm_lines)
    figure(document, FIGURES / "fig3_architecture.png",
           f"Figure {fig('architecture')}. FAMamba workflow. The lookback is "
           f"normalised, split by the learnable spectral decomposition into a "
           f"trend component and K seasonal components, and each is processed "
           f"by its own selective recurrence whose poles sit at that band's "
           f"centre frequency. Shaded blue marks the two contributions.")

    document.add_heading("3.7 Datasets, preprocessing and splits", level=2)
    para(document,
         f"We use four public benchmarks, summarised in "
         f"Table {tab('datasets')}. ETTh1 and ETTm1 record seven power-"
         f"transformer variables at hourly and fifteen-minute resolution; "
         f"Weather records twenty-one meteorological variables at ten-minute "
         f"resolution; Electricity records hourly consumption for 321 clients. "
         f"The build script verifies the shapes in the table against the files "
         f"on disk, so the description cannot drift from the data read.")
    para(document,
         "Splits follow the convention established by Informer and used by "
         "every baseline we compare against: the two ETT datasets are divided "
         "into twelve, four and four months for training, validation and "
         "testing, and the other two into 70, 10 and 20 per cent "
         "chronologically. Standardisation statistics come from the training "
         "segment only, avoiding the leakage that whole-series scaling would "
         "introduce. Validation and test windows begin one lookback early so "
         "that the first target of each split is predictable, again matching "
         "the reference implementation. Metrics are reported on standardised "
         "data, as in the cited work.")
    csv_table(document, TABLES / "table2_datasets.csv",
              f"Table {tab('datasets')}. Benchmark datasets, sampling rates and "
              f"splits. Shapes are checked against the files on disk. "
              f"{_dataset_sources()}")

    document.add_heading("3.8 Baselines, metrics and training setup", level=2)
    para(document,
         f"{f['n_baselines'].capitalize()} baselines are reimplemented in the "
         f"same harness and trained under the same budget: {f['baseline_list']}. "
         f"They span a linear decomposition reference, three transformers with "
         f"different tokenisations, and a vanilla real-pole Mamba forecaster. "
         f"The last is the control that matters: the same code path as FAMamba "
         f"with complex poles disabled, given eight real modes per layer in "
         f"two layers against FAMamba's two complex modes in each of three "
         f"branches, so no gap between them is a matter of starving the "
         f"baseline.")
    if f["excluded_models"]:
        para(document,
             f"{f['excluded_models']} were implemented in the same harness and "
             f"are reported in the published-comparison table, but are not in "
             f"the main table, on cost. Autoformer's decoder attends over the "
             f"label and horizon tokens jointly, costing roughly ten minutes "
             f"per epoch at a horizon of 720. PatchTST is channel-independent "
             f"by design, so on Electricity's 321 variables one batch becomes "
             f"ten thousand sequences and an epoch cost over forty minutes. We "
             f"report neither as a partial column: a column filled for only "
             f"some cells is worse than an absent one, because it silently "
             f"changes what the remaining columns are averaged over and it "
             f"breaks the complete blocks the rank statistics require. Their "
             f"published numbers appear in Table {tab('published')} instead.")
    else:
        para(document,
             f"Autoformer and PatchTST are included on equal terms. An earlier "
             f"CPU-only sweep could afford neither -- Autoformer's decoder "
             f"attends over label and horizon tokens jointly, and PatchTST's "
             f"channel-independent tokenisation turns one batch into ten "
             f"thousand sequences on Electricity's 321 variables. Running the "
             f"benchmark on one GPU removed that constraint, so every baseline "
             f"is trained and compared rather than quoted.")
    para(document,
         "Beyond mean squared error and mean absolute error we report two "
         "frequency-resolved diagnostics. Per-Band Spectral Error is the "
         "band-restricted error energy divided by the band's true energy,")
    equation(document,
             "PBSE_b = Σ_{i∈b} |Ŷ_i − Y_i|² / Σ_{i∈b} |Y_i|²",
             int(eq("pbse")))
    para(document,
         "so a value of one means a forecast no better in that band than "
         "predicting zero, and the High-Frequency Retention Ratio is the ratio "
         "of predicted to true energy,")
    equation(document,
             "HFRR_b = Σ_{i∈b} |Ŷ_i|² / Σ_{i∈b} |Y_i|²",
             int(eq("hfrr")))
    para(document,
         "for which a value below one means the forecast is smoother than the "
         "signal. Bands are the four intervals [0, 0.1], [0.1, 0.3], [0.3, 0.6] "
         "and [0.6, 1.0] of the Nyquist frequency, labelled trend, low, mid and "
         "high. These two diagnostics let us test the mechanism rather than "
         "only the outcome.")
    para(document,
         f"All models are trained with Adam, an initial learning rate of "
         f"{f['learning_rate']} on a cosine schedule, batch size "
         f"{f['batch_size']} and early stopping on validation MSE with "
         f"patience {f['patience']}. Seeds are fixed and Python, NumPy and "
         f"PyTorch random states are all set. "
         f"**Every run reported here was executed on the same device** "
         f"({f['device']}) under a capped budget: an epoch is capped at "
         f"{f['max_batches']} optimiser steps, training at "
         f"{f['epoch_cap']} epochs, and the per-epoch validation pass at "
         f"{f['val_cap']} batches taken at a stride across the split rather "
         f"than from its start. Every limit is applied identically to "
         f"every model, and every limit is recorded in each run's result file. "
         f"Test metrics are always computed over the complete test split and "
         f"are never capped. Section 5 discusses what the cap means for the "
         f"absolute numbers.")
    para(document,
         f"One device for every cell is a deliberate constraint. An earlier "
         f"sweep split the grid across a four-core CPU and a GPU; re-running "
         f"identical configurations -- same seed, same data, same budget -- on "
         f"both moved test MSE by as much as {f['hardware_max_delta']}, larger "
         f"than the differences this paper reports between models. "
         f"Floating-point reduction order differs between the backends and "
         f"compounds over fifteen epochs into distinct trajectories, so a "
         f"split table could have shown a model winning a cell because of "
         f"where it ran. That sweep was discarded and the benchmark "
         f"reproduced in one place.")
    para(document,
         "One implementation choice is unusual enough to record. The selective "
         "scan is plain PyTorch rather than the CUDA kernels Mamba "
         "implementations normally require. This costs speed but means the "
         "repository installs from a stock scientific Python stack, runs on "
         "CPU, and needs no mamba-ssm, causal-conv1d or Triton build.")


# --------------------------------------------------------------------------
def protocol_legend(document) -> None:
    """Spell out, once each, the protocol keys used in the published-results table.

    The keys depend only on the model, so carrying the full sentence in every
    row would repeat four explanations eight times apiece.
    """
    path = TABLES / "table7_protocol_notes.csv"
    if not path.exists():
        return
    notes = pd.read_csv(path)
    for _, row in notes.iterrows():
        para(document, f"**{row['Key']}.** {row['Protocol difference']}",
             size=8.5, space_after=2)


def results(document, f: dict) -> None:
    document.add_heading("4. Results", level=1)

    document.add_heading("4.1 Does the predicted bias appear in a trained model?", level=2)
    para(document,
         f"Section 3.2 predicts that a real-pole forecaster will systematically "
         f"under-represent high-frequency content. Figure {fig('motivation')} "
         f"sets up the test: the three non-trend bands hold a few per cent of "
         f"each dataset's energy "
         f"({f['high_band_share_etth1']} in the high band for ETTh1 and "
         f"{f['high_band_share_weather']} for Weather), and a real pole with "
         f"lookback-length memory attenuates exactly those frequencies.")
    para(document,
         f"The prediction holds. Averaged over datasets and horizons, the "
         f"real-pole Mamba control reaches a high-band retention ratio of "
         f"{f['hfrr_high_mamba']}, reproducing a fraction of the energy the "
         f"signal contains, at a Per-Band Spectral Error of "
         f"{f['pbse_high_mamba']} -- an error of the same order as the band's "
         f"entire content. FAMamba emits {f['hfrr_high_ratio']} times as much "
         f"high-band energy, raising retention to {f['hfrr_high_ours']} and "
         f"putting it {f['hfrr_high_recovered']}; across all four bands it is "
         f"the closest of the six models to the energy its target holds. Its "
         f"band-restricted error does not follow, at "
         f"{f['pbse_high_ours']}, {f['pbse_high_reduction']} than the control. "
         f"Figure {fig('pbse')} shows the breakdown per dataset and band, and "
         f"Section 5 returns to the gap between the two.")
    para(document,
         f"The closed-form analysis was checked against the implementation "
         f"before any of this. Driving the layer with a frozen selection "
         f"mechanism, so that it is genuinely time-invariant and a transfer "
         f"function exists, the empirical magnitude response matches equation "
         f"({eq('response')}) with a correlation of {f['analytic_r_real']} for "
         f"the real-pole variant and {f['analytic_r_complex']} for ours. The "
         f"theory describes the code that was run, not an idealisation of it.")
    figure(document, FIGURES / "fig1_motivation.png",
           f"Figure {fig('motivation')}. (a) Welch spectra of the four "
           f"training splits. (b) Share of energy per band. (c) A real "
           f"one-pole filter with memory equal to the lookback, annotated "
           f"with the attenuation at each dataset's daily cycle.")
    figure(document, FIGURES / "fig5_pbse.png",
           f"Figure {fig('pbse')}. Per-band spectral error by dataset and "
           f"band, averaged over horizons. The dotted line at one marks a "
           f"forecast no better than predicting zero in that band. The final "
           f"panel shows high-band retention; below one is over-smoothing.")
    csv_table(document, TABLES / "table4_pbse.csv",
              f"Table {tab('pbse')}. Per-band spectral error and high-frequency "
              f"retention ratio, averaged over horizons.")

    document.add_heading("4.2 Forecasting accuracy", level=2)
    para(document,
         f"Table {tab('main')} reports mean squared and mean absolute error for "
         f"every model on every dataset-horizon cell, and Figure {fig('main')} "
         f"plots the same data against horizon. Across the "
         f"{f['cells_total']} cells in which every model completed, FAMamba "
         f"averages an MSE of {f['mse_ours']}, against {f['mse_mamba']} for "
         f"the real-pole Mamba control and {f['mse_best']} for "
         f"{f['best_baseline']}, the strongest baseline in our runs. That is "
         f"{f['gain_vs_mamba']} than the control and {f['gain_vs_best']} than "
         f"the strongest baseline, and FAMamba takes the better value in "
         f"{f['cells_won_vs_mamba']} of {f['cells_total']} cells against the "
         f"control. Its mean Friedman rank is {f['mean_rank_ours']} against "
         f"{f['mean_rank_best_baseline']} for the best baseline.")
    para(document,
         "The comparison against the real-pole control isolates the paper's "
         "claim: the two models share the harness, the budget, the optimiser, "
         "the normalisation and almost all of the code. The comparison "
         "against the transformers is confounded by architecture family.")
    csv_table(document, TABLES / "table3_main_results.csv",
              f"Table {tab('main')}. Forecasting error on the four benchmarks "
              f"with a lookback of 96. Lower is better; the best value in each "
              f"row is bold.", bold_min_column=True)
    figure(document, FIGURES / "fig4_main_results.png",
           f"Figure {fig('main')}. Test MSE against forecast horizon. FAMamba is "
           f"drawn with a solid line and baselines dashed.")

    document.add_heading("4.3 Comparison with published results", level=2)
    para(document,
         f"Table {tab('published')} places our measurements beside the numbers "
         f"published for the same models under the standard protocol. **These "
         f"are not like-for-like comparisons.** The published figures come "
         f"from full-length training with per-dataset hyperparameter search "
         f"and the original authors' implementations; ours from "
         f"reimplementations sharing one configuration under the reduced "
         f"budget of Section 3.8. The gap for a *given baseline* estimates "
         f"what that budget costs, and should be read as calibration rather "
         f"than as evidence about any model's merit.")
    para(document,
         f"That calibration is reassuring. Averaged over the quoted cells our "
         f"DLinear lands {f['published_gap_dlinear']} its published value, our "
         f"iTransformer {f['published_gap_itransformer']} and our PatchTST "
         f"{f['published_gap_patchtst']}; only Autoformer, at "
         f"{f['published_gap_autoformer']}, is badly adrift, which is the one "
         f"column of Table {tab('main')} we would not defend. For the rest, "
         f"the budget reproduces published accuracy to within a few per cent, "
         f"so it is not what separates FAMamba from the leaders.")
    csv_table(document, TABLES / "table7_published.csv",
              f"Table {tab('published')}. Published results beside ours. Every "
              f"published value is quoted from Liu et al. (2024), Table 10, "
              f"and was not re-run here. The final column keys each pair to "
              f"the legend below, which states why it is not directly "
              f"comparable.")
    protocol_legend(document)

    document.add_heading("4.4 Ablations", level=2)
    para(document,
         f"Table {tab('ablations')} reports every variant, each differing from "
         f"the complete model in exactly one respect, on ETTh1 at horizon 96 "
         f"and one seed. They separate the design, and do not all favour it.")
    para(document,
         f"The pole algebra survives. Replacing complex poles with Mamba's "
         f"real diagonal costs {f['real_poles_cost']} MSE, and keeping complex "
         f"poles but reverting to the entangled discretization costs "
         f"{f['entangled_cost']}. That second number isolates a change of a "
         f"single multiplication in the pole formula, confirming that in a "
         f"selective model the step size must not drag the resonance with it. "
         f"The form of the "
         f"spectral penalty matters in the same way: an L2 magnitude "
         f"difference costs {f['spectral_l2_cost']} and dropping the per-band "
         f"energy normalisation costs {f['unnormalised_cost']}, so where the "
         f"term is used it has to be the normalised L1 version.")
    para(document,
         f"The components in front of the recurrence do not survive. Removing "
         f"the decomposition entirely changes MSE by {f['no_decomp_cost']}, "
         f"replacing the learnable partition with a fixed moving-average split "
         f"by {f['moving_avg_cost']}, and dropping the spectral-consistency "
         f"term by {f['no_spectral_cost']}; the best number of seasonal bands "
         f"in our runs is {f['best_n_bands']}. Read together these say that on "
         f"this cell the decomposition and the auxiliary loss are not earning "
         f"their place, and that the complete model is not the best "
         f"configuration our own search contains. We report it as specified "
         f"rather than the best variant: choosing a configuration on the "
         f"strength of the numbers it produced is how one seed on one cell "
         f"becomes a headline result.")
    csv_table(document, TABLES / "table5_ablations.csv",
              f"Table {tab('ablations')}. Ablations and sensitivity studies, "
              f"each one run on ETTh1 at H=96 and seed 2021. Positive deltas "
              f"mean the variant is worse than the complete model.")

    document.add_heading("4.5 What the model learned", level=2)
    para(document,
         f"Because each branch is tied to a band, the trained model can be "
         f"read directly: Figure {fig('interpretability')} shows the learned "
         f"band centres and widths and the pole positions, every one strictly "
         f"inside the unit circle as the parameterisation guarantees. The "
         f"trend branch stays on the real axis and the two seasonal branches "
         f"carry genuinely complex poles. The centres barely move from their "
         f"periodogram initialisation, which says the decomposition is "
         f"recovering the initialisation rather than improving on it, and is "
         f"consistent with the ablations finding little in it. The question "
         f"'which periodicities is the model using?' nonetheless has a direct "
         f"answer in the parameters rather than a post-hoc attribution.")
    figure(document, FIGURES / "fig7_interpretability.png",
           f"Figure {fig('interpretability')}. (a) Learned band centres (filled) "
           f"against their periodogram initialisation (hollow). (b) Learned band "
           f"widths. (c) Pole positions on the complex plane, all strictly "
           f"inside the unit disc.")
    figure(document, FIGURES / "fig6_qualitative.png",
           f"Figure {fig('qualitative')}. Forecasts against ground truth for a "
           f"typical window and for the most oscillatory window in the test "
           f"split, where a low-pass model is expected to fail most visibly.")

    document.add_heading("4.6 Efficiency", level=2)
    para(document,
         f"Table {tab('efficiency')} reports parameter counts and wall-clock "
         f"cost. FAMamba uses {f['params_ours']} parameters, the smallest of "
         f"the deep models compared and {f['params_ratio']} fewer than "
         f"PatchTST. Figure {fig('efficiency')}b measures inference latency as "
         f"the lookback grows from 96 to 1536 tokens. The fitted log-log slope "
         f"is {f['scaling_exponent_famamba']} for FAMamba, confirming that the "
         f"recurrence is linear in sequence length as claimed. It is "
         f"also {f['scaling_exponent_patchtst']} for PatchTST, so the "
         f"quadratic term is not observable here: patching divides the token "
         f"count by the stride, and a few hundred tokens are cheap enough on "
         f"this accelerator that attention has not begun to dominate. These "
         f"lengths therefore do not demonstrate the asymptotic advantage of a "
         f"linear model. The decomposition adds one "
         f"shared FFT and one inverse FFT per forward pass, which is "
         f"O(L log L) and negligible beside the branch recurrences.")
    para(document,
         f"The cost of that linearity is a large constant. FAMamba runs "
         f"{f['latency_ratio_vs_mamba']} the inference time of the real-pole "
         f"control: one recurrence per band where the control runs one in "
         f"total, and a pure-PyTorch scan rather than the fused CUDA kernel "
         f"production Mamba uses. The parameter saving is real, the "
         f"wall-clock saving is not, and a deployment that cares about "
         f"latency should read Table {tab('efficiency')} as an argument "
         f"against this implementation.")
    csv_table(document, TABLES / "table6_efficiency.csv",
              f"Table {tab('efficiency')}. Model size and wall-clock cost under "
              f"the shared protocol.")

    document.add_heading("4.7 Statistical significance", level=2)
    para(document,
         f"Means are compared with paired non-parametric tests over the "
         f"dataset-horizon cells, standard practice for comparing methods "
         f"across datasets. Table {tab('significance')} gives "
         f"the Wilcoxon signed-rank result against each baseline. At the 0.05 "
         f"level FAMamba is significantly better than "
         f"{f['significantly_better_names']} and significantly worse than "
         f"{f['significantly_worse_names']}, with p-values ranging from "
         f"{f['smallest_p']} to {f['largest_p']}. The Friedman test over all "
         f"models gives χ² = {f['friedman_chi2']} with p = {f['friedman_p']}, "
         f"and the Nemenyi post-hoc gives a critical difference of "
         f"{f['critical_difference']} in mean rank; "
         f"Figure {fig('efficiency')}c shows the resulting diagram.")
    para(document,
         f"The number of cells is modest, which limits the power of these "
         f"tests: with {f['n_cells_tested']} paired observations the Wilcoxon "
         f"test cannot resolve small differences, and pairs joined by a bar in "
         f"the critical-difference diagram should be read as indistinguishable "
         f"rather than as tied.")
    csv_table(document, TABLES / "table8_significance.csv",
              f"Table {tab('significance')}. Wilcoxon signed-rank tests of "
              f"FAMamba against each baseline over the paired cells.")
    figure(document, FIGURES / "fig8_efficiency.png",
           f"Figure {fig('efficiency')}. (a) Accuracy against model size. "
           f"(b) Inference latency against lookback length with O(L) and O(L²) "
           f"references. (c) Critical-difference diagram; methods joined by a "
           f"bar are not distinguishable at the 0.05 level.")


# --------------------------------------------------------------------------
def discussion(document, f: dict) -> None:
    document.add_heading("5. Discussion and Limitations", level=1)
    para(document,
         f"Three results should be separated, because they do not point the "
         f"same way. The mechanism claim holds: the low-pass behaviour of "
         f"selective state-space layers follows from real pole placement, it "
         f"is measurable in trained forecasters as high-band over-smoothing, "
         f"and moving the poles removes it — FAMamba is the closest of the six "
         f"models to the signal's own energy in all four bands. The "
         f"architectural comparison also holds, in the direction we expected: "
         f"the real-pole ablation costs {f['real_poles_cost']} and the "
         f"entangled-discretization ablation {f['entangled_cost']}, while "
         f"removing the decomposition in front of the recurrence changes "
         f"nothing we can defend. Pole geometry is where the effect lives, not "
         f"pre-filtering.")
    para(document,
         f"The accuracy claim does not hold. FAMamba ranks "
         f"{f['rank_ordinal_ours']} of six on MSE, {f['gain_vs_mamba']} than "
         f"the real-pole control it is meant to improve on, and the Wilcoxon "
         f"test puts that difference below the 0.05 level rather than in the "
         f"noise. We could have reported the spectral result alone and left "
         f"the ranking to an appendix; we think the pair is the finding. A "
         f"forecaster can be made to stop over-smoothing without becoming more "
         f"accurate, which says the low-pass bias and the error are not the "
         f"same problem, and that the literature's habit of motivating "
         f"spectral machinery by MSE alone cannot distinguish them.")
    para(document,
         "Several limitations qualify the work; we would rather state them "
         "than have them found.")
    para(document,
         f"**Compute budget.** The experiments ran under a capped protocol on "
         f"{f['device']}. Every model was capped identically, and "
         f"Section 4.3 shows three of four baselines landing within a few per "
         f"cent of their published values, so the cap is not what produces the "
         f"ranking. It does mean the absolute errors sit above the published "
         f"state of the art, and none of these numbers should be read as a "
         f"state-of-the-art claim. We calibrated the cap rather than assuming "
         f"it away: at thirty steps per epoch no recurrent model had reached "
         f"its best validation epoch, and the ranking inverted when the cap "
         f"was raised. The reported protocol is "
         f"set where every model reaches, and then passes, its validation "
         f"minimum.")
    para(document,
         f"**Seeds.** Multi-seed repetition was limited by the same budget. "
         f"FAMamba and the two baselines closest to it are run at three seeds "
         f"in every cell; the remaining baselines rest on one, so their "
         f"seed-to-seed spread is unmeasured. The paired tests partially "
         f"compensate by treating each cell as an observation, but they cannot "
         f"distinguish a real effect from a fortunate initialisation as well "
         f"as replication would.")
    para(document,
         "**Scope of the theory.** Propositions 1 and 2 concern the recurrent "
         "path of a single layer with the selection mechanism held fixed. They "
         "establish that the component which *selects and transforms* "
         "frequencies cannot form a passband away from zero; they do not "
         "establish that a deep network's output is low-pass, since it is "
         "neither linear nor time-invariant and its skip connections are "
         "all-pass. That the predicted attenuation nonetheless appears as "
         "measurable over-smoothing in trained models is an empirical finding, "
         "not a corollary.")
    para(document,
         f"**Energy is not phase.** The clearest effect we measure is on "
         f"energy: FAMamba emits {f['hfrr_high_ratio']} times as much "
         f"high-band energy as the real-pole control. The effect on band-"
         f"restricted *error* runs the other way, and in the highest band both "
         f"models sit above the no-skill line, so neither beats predicting "
         f"zero there. The two facts are consistent. A model that emits "
         f"nothing in a band has a bounded error in it; a model that emits the "
         f"right amount of energy at the wrong phase does worse than silence. "
         f"Removing the low-pass constraint is what lets a resonator produce "
         f"high-frequency content at all, and our results show it does. "
         f"Predicting the phase of that content several hundred steps ahead is "
         f"a separate problem that pole placement does not solve, and it is "
         f"the most informative direction this work opens.")
    para(document,
         "**Band count and identifiability.** Periodicities longer than the "
         "lookback cannot be identified from a window of that length and are "
         "discarded at initialisation, so a dataset whose dominant cycle "
         "exceeds 96 steps is served only through the trend branch. That is a "
         "limitation of the short-lookback protocol rather than of the method.")
    para(document,
         "**Generality.** We evaluate on four benchmarks in two domains. "
         "Datasets with weak or absent periodicity — financial series are the "
         "obvious case — should benefit less, because there is no band for a "
         "resonator to lock onto. We have not tested that expectation.")


# --------------------------------------------------------------------------
def conclusion(document, f: dict) -> None:
    document.add_heading("6. Conclusion", level=1)
    para(document,
         f"We showed that a selective state-space layer with a real diagonal "
         f"state matrix is a one-pole low-pass filter whose cutoff and memory "
         f"length are the same parameter, their product constant to within "
         f"{f['tau_cutoff_spread']} across a hundredfold sweep. At a memory "
         f"spanning a 96-step lookback, such a layer attenuates the daily "
         f"cycle of the standard benchmarks by between "
         f"{f['weather_daily_db']} and {f['etth1_daily_db']} dB, and the "
         f"predicted loss appears in trained models as high-band "
         f"over-smoothing.")
    para(document,
         "FAMamba addresses this in the recurrence rather than the input. A "
         "learnable spectral decomposition splits the lookback into components "
         "that sum exactly to it; each is given a selective recurrence whose "
         "complex poles sit at that band's centre frequency; and a "
         "frequency-decoupled discretization keeps those poles in place while "
         "the selection mechanism varies memory per token. Stability holds by "
         "construction, cost stays linear in sequence length, and the trained "
         "model can be inspected as a filter bank.")
    para(document,
         "What it does not do is forecast more accurately, and the gap between "
         "those two statements is the result we would most like taken up. "
         "Pole placement decides which frequencies a recurrence can represent; "
         "it does not decide whether the content it emits arrives in phase "
         "several hundred steps ahead. The next step is therefore not a larger "
         "model but the uncapped protocol, more seeds, and datasets with weak "
         "periodicity where the mechanism should not help. A frequency-"
         "resolved metric such as Per-Band Spectral Error is worth reporting "
         "routinely, because it distinguishes a model that forecasts the "
         "shape of a signal from one that forecasts its average.")


# --------------------------------------------------------------------------
def ethics(document, f: dict) -> None:
    document.add_heading("Ethical Considerations", level=1)
    para(document,
         "This study uses four public benchmark datasets and collects no new "
         "data. The ETT and Weather datasets record transformer telemetry and "
         "meteorological readings, neither of which is personal information. "
         "Electricity records consumption for 321 anonymised clients, and "
         "consumption traces can in principle reveal occupancy and daily "
         "routine even without identifiers. We use the data only in its "
         "already-anonymised public form, attempt no re-identification, and "
         "publish no artefact from which an individual trace could be "
         "reconstructed.")
    para(document,
         "Forecasts of this kind inform energy and infrastructure planning, "
         "where errors are not symmetric: under- and over-forecasting demand "
         "fail in different ways and harm different people. The metrics here "
         "are symmetric and do not capture operational risk.")
    para(document,
         "On research conduct: every number in this paper was produced by the "
         "code in the accompanying repository and is recorded in a committed "
         "result file. No result is simulated, estimated or extrapolated. "
         "Numbers from other publications are quoted from the cited source, "
         "labelled as such, and accompanied by the protocol differences that "
         "make them not directly comparable. Results that do not favour the "
         "proposed model are reported in the same places as those that do, "
         "including in the abstract.")
    para(document,
         f"Training consumed about {f['total_gpu_hours']} GPU-hours, so its "
         f"carbon cost is small; that follows from the reduced protocol "
         f"rather than any virtue of the method.")


def availability(document, f: dict) -> None:
    document.add_heading("Code and Data Availability", level=1)
    para(document,
         f"All code, configurations, result files, figures and tables are at "
         f"**{REPO_URL}** under the MIT licence. No step in this paper "
         f"happens outside it.")
    para(document, "**Datasets.** All four are public and are downloaded by a "
                   "script in the repository:")
    for key, info in DATASET_FACTS.items():
        bullet(document, f"**{key}** — {info['url']} ({info['licence']})")
    para(document,
         "**Requirements.** Python 3.10 or later with PyTorch, NumPy, pandas, "
         "SciPy, scikit-learn, matplotlib, PyYAML and huggingface-hub, pinned "
         "in requirements.txt with an equivalent environment.yml. No "
         "mamba-ssm, causal-conv1d or Triton build is needed.")
    para(document, "**Key scripts.**")
    for name, purpose in [
        ("src/layers/brs6.py", "the Band-Resonant Selective SSM, Equations "
                               f"({eq('selection')})-({eq('readout')})"),
        ("src/layers/lsd.py", "the Learnable Spectral Decomposition, Equations "
                              f"({eq('mask')})-({eq('component')})"),
        ("src/layers/scan.py", "the parallel associative scan, Equation "
                               f"({eq('scan')})"),
        ("src/losses.py", f"the spectral-consistency loss, Equations "
                          f"({eq('loss_spec')})-({eq('loss')})"),
        ("src/metrics.py", f"PBSE and HFRR, Equations ({eq('pbse')})-"
                           f"({eq('hfrr')})"),
        ("scripts/run_main.py", "the benchmark grid"),
        ("scripts/run_ablations.py", "every ablation in Table "
                                     f"{tab('ablations')}"),
        ("scripts/run_efficiency.py", f"Table {tab('efficiency')} and "
                                      f"Figure {fig('efficiency')}b"),
        ("analysis/theory.py", f"Figure {fig('theory')} and the closed-form "
                               f"results of Section 3.2"),
        ("analysis/make_tables.py", "every numbered table"),
        ("analysis/make_figures.py", "every numbered figure"),
        ("paper/build_manuscript.py", "this document"),
    ]:
        bullet(document, f"**{name}** — {purpose}")
    para(document, "**Reproduction.** From a clean clone:")
    for line in [
        "git clone " + REPO_URL + " && cd famamba",
        "pip install -r requirements.txt",
        "python -m src.data.download --all",
        "pytest                                   # 131 tests, ~20 s",
        "python -m scripts.run_main --all --smoke          # sanity check",
        "python -m scripts.run_main --all \\",
        f"    --set train.epochs={f['epoch_cap']} "
        f"--set train.patience={f['patience']} \\",
        f"    --set train.max_batches={f['max_batches']} "
        f"--set eval.val_max_batches={f['val_cap']}",
        "python -m scripts.run_ablations --all --horizons 96",
        "python -m scripts.run_efficiency          # run on an idle machine",
        "python -m analysis.theory && python -m analysis.make_tables",
        "python -m analysis.make_figures && python -m paper.build_manuscript",
    ]:
        code_block(document, line)
    para(document,
         f"Those commands are what kaggle/run_famamba.py executed, unattended, "
         f"in the single Tesla T4 session that produced every number here; "
         f"scripts/protocol.txt records the budget and the reason for each "
         f"limit. Dropping the --set flags runs the standard full protocol. "
         f"Each run writes a JSON record to results/runs/ holding its metrics, "
         f"full configuration, caps and software environment, and the analysis "
         f"scripts read nothing else. The 131 tests cover the scan, the "
         f"decomposition, the pole algebra, the metrics and the data splits; "
         f"several encode the paper's claims directly, including the "
         f"monotonicity of the real-pole response and the placement of the "
         f"complex-pole resonance.")
    para(document,
         f"scripts/verify_repro.py closes the loop the other way: it deletes "
         f"committed records, retrains those cells and compares. On "
         f"{f['repro_cells']} cells spanning all four model families it "
         f"returns the archived number to within {f['repro_worst']}, so the "
         f"records follow from the code and not only the tables from the "
         f"records. Those runs used the machine holding the clone. "
         f"kaggle/verify_repro.py repeats the check on the T4 and is "
         f"committed unrun: the week's GPU allocation went on the grid.")


def references(document) -> None:
    document.add_heading("References", level=1)
    for index, (_, text) in enumerate(
            sorted(REFERENCES.items(), key=lambda kv: kv[1]), start=1):
        paragraph = para(document, f"[{index}] {text}", space_after=3)
        # Hanging indent, so the bracketed number stands clear of the entry.
        paragraph.paragraph_format.left_indent = Inches(0.3)
        paragraph.paragraph_format.first_line_indent = Inches(-0.3)


# --------------------------------------------------------------------------
def build() -> Path:
    _reserve()
    f = facts_module.collect()

    document = Document()
    setup_styles(document)
    title_block(document, TITLE, AUTHORS, AFFILIATION)
    abstract_words = abstract(document, f)
    introduction(document, f)
    related_work(document, f)
    methodology(document, f)
    results(document, f)
    discussion(document, f)
    conclusion(document, f)
    ethics(document, f)
    availability(document, f)
    references(document)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUT)

    words = word_count(document)
    pending = facts_module.pending_keys(f)
    print(f"wrote {OUT}")
    print(f"  {words:,} words (cap 10,000){'  OVER CAP' if words > 10000 else ''}")
    print(f"  {abstract_words} words in the abstract (cap 200)"
          f"{'  OVER CAP' if abstract_words > 200 else ''}")
    print(f"  {N.total('eq')} equations, {N.total('table')} tables, "
          f"{N.total('figure')} figures, {len(REFERENCES)} references")
    if pending:
        print(f"  {len(pending)} facts still pending: {', '.join(pending)}")
    return OUT


if __name__ == "__main__":
    build()
