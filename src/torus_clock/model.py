"""Chronos-Bolt: loading, residual-stream capture and in-place edits.

Layer names, used everywhere in the project:
    "layer 0"      patch embeddings, [B, N, 512] (no [REG] token yet)
    "layer i"      output of encoder block i (1..6), [B, N + 1, 512], [REG] last
    "encoder out"  after the encoder's final norm: what the decoder reads
"""
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from chronos.chronos_bolt import ChronosBoltModelForForecasting, ChronosBoltOutput

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
Model = ChronosBoltModelForForecasting


def load_model(name: str = "chronos-bolt-small") -> Model:
    """Pretrained model from models/<name>, in eval mode."""
    return Model.from_pretrained(MODELS_DIR / name).eval()


def untrained_like(model: Model, seed: int = 0) -> Model:
    """Same architecture, fresh random weights: the 'what does the architecture give for free' baseline."""
    torch.manual_seed(seed)
    return Model(model.config).eval()


def _block(model: Model, layer: str) -> torch.nn.Module:
    return model.input_patch_embedding if layer == "layer 0" else model.encoder.block[int(layer.split()[-1]) - 1]


def capture(model: Model, context) -> tuple[dict[str, torch.Tensor], ChronosBoltOutput]:
    """One forward pass. Returns the residual stream at every layer (see module docstring) and the output."""
    captured: dict[str, torch.Tensor] = {}

    def save(name):
        def hook(module, inputs, output):
            captured[name] = (output[0] if isinstance(output, tuple) else output).detach()
        return hook

    names = [f"layer {i}" for i in range(len(model.encoder.block) + 1)]
    handles = [_block(model, n).register_forward_hook(save(n)) for n in names]
    handles.append(model.encoder.final_layer_norm.register_forward_hook(save("encoder out")))
    try:
        with torch.no_grad():
            out = model(torch.as_tensor(context))
    finally:
        for h in handles:
            h.remove()
    return captured, out


def run_with_edit(model: Model, context, layer: str, edit: Callable[[torch.Tensor], torch.Tensor]) -> ChronosBoltOutput:
    """Forward pass with the patch tokens at `layer` replaced by edit(tokens). [REG] is left unchanged."""
    context = torch.as_tensor(context)
    n_patch = context.shape[1] // model.chronos_config.input_patch_size

    def hook(module, inputs, output):
        h = (output[0] if isinstance(output, tuple) else output).clone()
        h[:, :n_patch] = edit(h[:, :n_patch])
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handle = _block(model, layer).register_forward_hook(hook)
    try:
        with torch.no_grad():
            return model(context)
    finally:
        handle.remove()


def forecast(model: Model, context) -> np.ndarray:
    """Median forecast, [B, 64]."""
    with torch.no_grad():
        return model(torch.as_tensor(context)).quantile_preds[:, 4].numpy()


def patch_tokens(acts: dict[str, torch.Tensor], layer: str, n_patch: int, last: bool = False) -> np.ndarray:
    """Patch tokens of one layer as numpy, without [REG]: [B, n_patch, D]. last=True takes the last n_patch."""
    a = acts[layer]
    n = a.shape[1] - (layer != "layer 0")              # number of patch tokens in this capture
    return a[:, n - n_patch:n].cpu().numpy() if last else a[:, :n_patch].cpu().numpy()
