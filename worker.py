import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from flux_vae import AutoEncoder
from steppe_flux import load_model, upscale


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4194304), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected weights: {path.name}")


def tiled(vae, z):
    # Decode overlapping windows and feather their shared edges on CPU.
    h, w = z.shape[-2:]
    out = torch.zeros(1, 3, h * 16, w * 16)
    weights = torch.zeros_like(out[:, :1])
    def offsets(n):
        starts = [0]
        while starts[-1] + 64 < n:
            starts.append(min(starts[-1] + 48, n - 64))
        return starts
    for y in offsets(h):
        for x in offsets(w):
            tile = vae.decode(z[:, :, y:y+64, x:x+64]).float().cpu()
            a, b = tile.shape[-2:]
            def ramp(n):
                return torch.arange(1, n+1).minimum(torch.arange(n, 0, -1)).clamp(max=256).float()
            mask = ramp(a)[:, None] * ramp(b)
            region = (..., slice(16*y, 16*y+a), slice(16*x, 16*x+b))
            out[region] += tile * mask
            weights[region] += mask
    return out / weights


@torch.inference_mode()
def main(folder, models):
    start = time.perf_counter()
    def mark(label):
        nonlocal start
        torch.cuda.synchronize()
        print(f"[Steppe] {label} {time.perf_counter()-start:.2f}s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
        start = time.perf_counter()

    cfg = json.loads((folder / "job.json").read_text())
    model = models / "Steppe/steppe_flux_2_200M_1step.safetensors"
    ae = models / "VAE/Steppe-PiD/flux2_ae.safetensors"
    verify(model, "66adb14dab1db5115f3db3d9ee439ca528d630c92734ecc6542c8284b48a092a")
    verify(ae, "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3")
    vae = AutoEncoder().eval()
    vae.load_state_dict(load_file(str(ae)), strict=True)
    vae.to("cuda", torch.bfloat16)
    up = load_model(model).to("cuda")
    mark("Load")
    tiles = []
    for i, seed in enumerate(cfg["seeds"]):
        rgb = load_file(str(folder / f"in{i}.safetensors"))["rgb"]
        h, w = rgb.shape[-2:]
        z = vae.encode(rgb.to("cuda", torch.bfloat16))
        if z.shape != (1, 128, h//16, w//16):
            raise ValueError("Invalid packed latent")
        mark("Encode")
        high = upscale(up, z.float().cpu(), seed, cfg["hff"], cfg["guidance"]).to("cuda", torch.bfloat16)
        mark("Upscale")
        retry = h*w*4 > 1536*1024
        if not retry:
            try:
                result = vae.decode(high).float().cpu()
            except torch.cuda.OutOfMemoryError:
                retry = True
        if retry:
            torch.cuda.empty_cache()
            result = tiled(vae, high)
        mark("Decode tiled" if retry else "Decode full")
        if result.shape != (1, 3, h*2, w*2) or not torch.isfinite(result).all():
            raise ValueError("Invalid Steppe output")
        save_file({"rgb": result.clamp_(-1, 1).contiguous()}, str(folder / f"out{i}.safetensors"))
        tiles.append(retry)
    (folder / "tiles.json").write_text(json.dumps(tiles))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
