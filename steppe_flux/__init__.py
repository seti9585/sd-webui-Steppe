"""FLUX.2 single-image inference adapted from TensorForger Steppe (MIT, see LICENSE)."""

import json

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .flux_transformer import WINDOW_SIZE, SteppeFluxTransformer, parse_config


def load_model(path):
    with safe_open(str(path), framework="pt") as weights:
        meta = weights.metadata()
    if meta["steppe.latent_space"] != "flux_2" or meta["steppe.kind"] != "single_step":
        raise ValueError("Expected a FLUX.2 single-step upscaler")
    config = parse_config(json.loads(meta["steppe.model_config"]))
    model = SteppeFluxTransformer(config, guided=True).to(torch.bfloat16)
    model.load_state_dict(load_file(str(path)))
    return model.eval().requires_grad_(False)


@torch.no_grad()
def upscale(model, packed, seed, hff, guidance):
    # Unpack the normalized VAE channels into a single frame on the 1/8 grid.
    device = model.input_conv.weight.device
    h, w = packed.shape[-2:]
    source = packed.to(device).reshape(1, 32, 2, 2, 1, h, w)
    source = source.permute(0, 1, 4, 5, 2, 6, 3).reshape(1, 32, 1, h*2, w*2)
    multiple = WINDOW_SIZE // 2
    bottom, right = -(h*2) % multiple, -(w*2) % multiple
    if bottom or right:
        source = torch.nn.functional.pad(source, (0, right, 0, bottom, 0, 0), mode="replicate")

    # Match upstream's CPU generator and 5-D noise layout, including padded cells.
    height, width = source.shape[-2:]
    generator = torch.Generator().manual_seed(int(seed))
    noise = torch.randn((1, 32, 1, height*2, width*2), generator=generator).to(device)
    sigma = torch.ones(1, device=device)
    detail = torch.full((1,), max(float(hff), 0.0), device=device)
    mask = torch.full((1,), hff >= 0, device=device)
    strength = torch.full((1,), float(guidance), device=device)
    velocity = model(noise.to(model.dtype), sigma, source.to(model.dtype), detail, mask, strength)
    high = model.from_residual(noise.float() - velocity.float(), source)
    cropped = high[:, :, :, :h*4, :w*4].float()
    result = cropped.reshape(1, 32, 1, h*2, 2, w*2, 2).permute(0, 1, 4, 6, 2, 3, 5)
    return result.reshape(1, 128, h*2, w*2).cpu()
