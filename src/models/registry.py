"""Model construction from a run config.

Every model receives the same three positional facts (lookback, horizon, number
of variables) and otherwise reads only its own ``model:`` block, so adding a
baseline never perturbs the others.
"""

from __future__ import annotations

import numpy as np
import torch.nn as nn

from .baselines import Autoformer, DLinear, ITransformer, PatchTST, VanillaMamba
from .famamba import FAMamba


def _famamba(seq_len, pred_len, n_vars, model_cfg, init_centres):
    lsd = model_cfg.get("lsd", {}) or {}
    brs6 = model_cfg.get("brs6", {}) or {}
    return FAMamba(
        seq_len=seq_len,
        pred_len=pred_len,
        n_vars=n_vars,
        d_model=model_cfg.get("d_model", 128),
        n_layers=model_cfg.get("n_layers", 2),
        d_state=model_cfg.get("d_state", 4),
        d_conv=model_cfg.get("d_conv", 4),
        expand=model_cfg.get("expand", 1),
        dropout=model_cfg.get("dropout", 0.1),
        n_bands=model_cfg.get("n_bands", 3),
        head_dim=model_cfg.get("head_dim", 32),
        channel_mixing=model_cfg.get("channel_mixing", False),
        bidirectional=model_cfg.get("bidirectional", False),
        chunk_size=model_cfg.get("chunk_size", 32),
        grad_checkpoint=model_cfg.get("grad_checkpoint", True),
        lsd_enabled=lsd.get("enabled", True),
        lsd_mode=lsd.get("mode", "learnable"),
        learn_centers=lsd.get("learn_centers", True),
        learn_widths=lsd.get("learn_widths", True),
        min_width=lsd.get("min_width", 0.01),
        complex_poles=brs6.get("complex_poles", True),
        decouple_delta=brs6.get("decouple_delta", True),
        lock_resonance=brs6.get("lock_resonance", True),
        learn_omega=brs6.get("learn_omega", True),
        dt_min=brs6.get("dt_min", 0.001),
        dt_max=brs6.get("dt_max", 0.1),
        init_centres=init_centres if lsd.get("init_from_periodogram", True) else None,
    )


BUILDERS = {
    "famamba": _famamba,
    "vanilla_mamba": lambda s, p, n, c, _: VanillaMamba(s, p, n, **c),
    "dlinear": lambda s, p, n, c, _: DLinear(s, p, n, **c),
    "patchtst": lambda s, p, n, c, _: PatchTST(s, p, n, **c),
    "itransformer": lambda s, p, n, c, _: ITransformer(s, p, n, **c),
    "autoformer": lambda s, p, n, c, _: Autoformer(s, p, n, **c),
}


def build_model(cfg, init_centres: np.ndarray | None = None) -> nn.Module:
    """Instantiate the configured model.

    ``init_centres`` normally comes from the Welch periodogram of the training
    split. When it is omitted the centres still fall back to the dominant cycles
    declared in the dataset config (24 h and 168 h for ETTh1, and so on) rather
    than to an arbitrary grid, so a model built outside the training script is
    initialised the same way.
    """
    name = str(cfg.get_path("model.name")).lower()
    if name not in BUILDERS:
        raise ValueError(f"unknown model {name!r}; available: {sorted(BUILDERS)}")

    model_cfg = dict(cfg.get_path("model", {}))
    model_cfg.pop("name", None)
    model_cfg.setdefault("label_len", int(cfg.get_path("data.label_len", 48)))

    if name == "famamba" and init_centres is None:
        from ..data.stats import band_centres_from_series

        init_centres = band_centres_from_series(
            np.empty((0, 1), dtype=np.float32),
            n_bands=int(model_cfg.get("n_bands", 3)),
            known_periods=cfg.get_path("data.known_periods"),
            seq_len=int(cfg.get_path("data.seq_len")),
        )

    return BUILDERS[name](
        int(cfg.get_path("data.seq_len")),
        int(cfg.get_path("data.pred_len")),
        int(cfg.get_path("data.n_vars")),
        model_cfg,
        init_centres,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
