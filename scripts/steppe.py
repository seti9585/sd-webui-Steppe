import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import gradio as gr
import torch
from safetensors.torch import load_file, save_file
from modules import scripts, shared, devices, paths_internal
from modules.processing import DecodedSamples
from ldm_patched.modules import latent_formats, model_management

MODELS = Path(paths_internal.models_path).resolve()
EXT = Path(__file__).resolve().parents[1]
MODEL = "steppe_flux_2_200M_1step.safetensors"
MODES = ["Latent Blend", "Detail Injection", "Standalone"]
DETAIL = ["Auto"] + [f"{i/20:.2f}" for i in range(21)]
IDS = ("txt2img_width", "txt2img_height", "txt2img_hr-checkbox")


def files():
    for path in (MODELS / "Steppe" / MODEL, MODELS / "VAE/Steppe-PiD/flux2_ae.safetensors",
                 EXT / "worker.py", EXT / "flux_vae.py", EXT / "steppe_flux/__init__.py",
                 EXT / "steppe_flux/flux_transformer.py"):
        if not path.is_file():
            raise FileNotFoundError(str(path))


def preview(w, h, hr, enabled, mode):
    if not enabled:
        return "Steppe is off."
    w, h = int(w), int(h)
    if min(w, h) < 64 or w % 16 or h % 16 or w*h > 1048576:
        return "Skipped: use multiples of 16, up to 1,048,576 base pixels."
    if bool(hr) != (mode != "Standalone"):
        return "Standalone requires Hires.fix off. Blend and Detail require Hires.fix on."
    try:
        files()
    except (OSError, ValueError) as exc:
        return f"Skipped: {exc}"
    return f"{w} x {h} -> {2*w} x {2*h}" + (" | Requires a Latent upscaler at exactly 2x, no crop." if hr else "")


def check_model(p):
    if not getattr(p.sd_model, "is_sdxl", False) or getattr(p.sd_model, "is_sdxl_inpaint", False):
        raise ValueError("Requires SDXL / Illustrious")
    if type(p.sd_model.forge_objects.unet.model.model_config.latent_format) is not latent_formats.SDXL:
        raise ValueError("Unsupported latent format")


def validate(p, mode, strength, detail, guidance):
    check_model(p)
    if mode not in MODES or detail not in DETAIL or not 1 <= guidance <= 2 or not 0 <= strength <= 1:
        raise ValueError("Invalid Steppe settings")
    for script in p.scripts.alwayson_scripts:
        if Path(script.filename or "").name.lower() == "pid_reforge.py" and p.script_args[script.args_from]:
            raise ValueError("PiD enabled")
    msg = preview(p.width, p.height, p.enable_hr, True, mode)
    if "->" not in msg:
        raise ValueError(msg)
    if p.enable_hr and (not p.latent_scale_mode or p.truncate_x or p.truncate_y or
                        (p.hr_upscale_to_x, p.hr_upscale_to_y) != (2*p.width, 2*p.height)):
        raise ValueError("Select a Latent upscaler at exactly 2x without cropping")


def stopped():
    return shared.state.interrupted or shared.state.skipped


@torch.inference_mode()
def run(p, samples, detail, guidance):
    if not torch.is_tensor(samples) or samples.shape[1:] != (4, p.height//8, p.width//8):
        raise ValueError("Expected base SDXL latents")
    start = p.iteration*p.batch_size
    seeds = [int(s) for s in p.all_seeds[start:start+len(samples)]]
    if len(seeds) != len(samples):
        raise ValueError("Missing batch seeds")
    job = dict(seeds=seeds, hff=-1 if detail == "Auto" else float(detail), guidance=float(guidance))
    with tempfile.TemporaryDirectory(prefix="steppe-") as job_dir:
        folder = Path(job_dir)
        (folder / "job.json").write_text(json.dumps(job))
        for i, sample in enumerate(samples):
            if stopped():
                raise InterruptedError()
            rgb = p.sd_model.decode_first_stage(sample[None]).float().cpu()
            if rgb.shape != (1, 3, p.height, p.width) or not torch.isfinite(rgb).all():
                raise ValueError("Invalid SDXL decode")
            save_file({"rgb": rgb.clamp(-1, 1).contiguous()}, str(folder / f"in{i}.safetensors"))
        model_management.unload_all_models()
        devices.torch_gc()
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HOME=str(folder), TEMP=job_dir, TMP=job_dir)
        cmd = [sys.executable, "-I", "-B", str(EXT / "worker.py"), job_dir, str(MODELS)]
        with subprocess.Popen(cmd, cwd=EXT, env=env) as proc:
            try:
                while proc.poll() is None:
                    if stopped():
                        raise InterruptedError()
                    time.sleep(0.2)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if proc.returncode:
                raise RuntimeError(f"Steppe worker exit {proc.returncode}")
        out = torch.cat([load_file(str(folder / f"out{i}.safetensors"))["rgb"] for i in range(len(seeds))])
        if stopped() or out.shape != (len(seeds), 3, p.height*2, p.width*2) or not torch.isfinite(out).all():
            raise ValueError("Incomplete batch")
        return out, any(json.loads((folder / "tiles.json").read_text()))


def blend(x, y, mode, strength):
    if x.shape != y.shape:
        raise ValueError("Hires latent shape mismatch")
    delta = y.float() - x.float()
    if mode == "Detail Injection":
        delta -= torch.nn.functional.avg_pool2d(delta, 3, 1, 1, count_include_pad=False)
    result = (x.float() + strength*delta).to(x)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite Hires latent")
    return result


def record(p, mode, strength, detail, guidance, tiled):
    p.extra_generation_params.update({
        "Steppe": "FLUX.2 200M 1step", "Steppe mode": mode, "Steppe strength": strength,
        "Steppe HFF": detail, "Steppe guidance": guidance, "Steppe hash": "66adb14dab1d",
        "Steppe VAE": "flux2_ae 868fe7b343cc", "Steppe scale": "2x",
        "Steppe output": f"{2*p.width}x{2*p.height}", "Steppe tiled": str(tiled)})


class Script(scripts.Script):
    def __init__(self):
        super().__init__()
        self.base = {}

    def title(self):
        return "Steppe"

    def show(self, is_img2img):
        return None if is_img2img else scripts.AlwaysVisible

    def after_component(self, component, **kwargs):
        if component.elem_id in IDS:
            self.base[component.elem_id] = component

    def ui(self, is_img2img):
        with gr.Accordion("Steppe | FLUX.2 200M 1-step", open=False):
            enabled = gr.Checkbox(label="Enable Steppe (2x)", value=False)
            mode = gr.Dropdown(label="Mode", choices=MODES, value=MODES[0])
            strength = gr.Slider(0, 1, value=0.35, step=0.05, label="Steppe strength in Hires.fix")
            detail = gr.Dropdown(label="Detail (HFF)", choices=DETAIL, value="Auto")
            guidance = gr.Slider(1, 2, value=1, step=0.05, label="Steppe guidance")
            note = gr.Markdown("Blend / Detail require Hires.fix with a 2x Latent upscaler. Standalone requires Hires.fix off.")
            if all(k in self.base for k in IDS):
                inputs = [self.base[k] for k in IDS] + [enabled, mode]
                for control in inputs:
                    control.change(fn=preview, inputs=inputs, outputs=note, show_progress="hidden")
        self.infotext_fields = [(enabled, lambda d: bool(d.get("Steppe"))),
                                (mode, "Steppe mode"), (strength, "Steppe strength"),
                                (detail, "Steppe HFF"), (guidance, "Steppe guidance")]
        return [enabled, mode, strength, detail, guidance]

    def process_before_every_sampling(self, p, enabled, mode, strength, detail, guidance, **kwargs):
        if not p.is_hr_pass:
            p._steppe_pending = None
            for key in list(p.extra_generation_params):
                if key == "Steppe" or key.startswith("Steppe "):
                    del p.extra_generation_params[key]
        if not enabled or not p.enable_hr or strength == 0:
            return
        if p.is_hr_pass:
            pending = getattr(p, "_steppe_pending", None)
            p._steppe_pending = None
            if pending is None or stopped():
                return
            try:
                check_model(p)
                rgb, tiled = pending
                x = kwargs["x"]
                with torch.inference_mode(), torch.random.fork_rng(devices=[x.device] if x.is_cuda else []):
                    y = torch.cat([p.sd_model.encode_first_stage(img[None].to(x.device)) for img in rgb])
                    x.copy_(blend(x, y, mode, strength))
                record(p, mode, strength, detail, guidance, tiled)
            except Exception:
                traceback.print_exc()
            return
        try:
            validate(p, mode, strength, detail, guidance)
        except Exception as exc:
            print(f"[Steppe] Skipped: {exc}")
            return
        # Capture the result while checkpoint A is still active. Never patch a global class.
        sampler = p.sampler
        original = sampler.sample
        def capture(*args, **kw):
            sampler.sample = original
            samples = original(*args, **kw)
            try:
                if not stopped():
                    p._steppe_pending = run(p, samples, detail, guidance)
            except Exception:
                traceback.print_exc()
            return samples
        sampler.sample = capture

    def post_sample(self, p, ps, enabled, mode, strength, detail, guidance):
        if not enabled or p.enable_hr or stopped():
            return
        try:
            validate(p, mode, strength, detail, guidance)
            out, tiled = run(p, ps.samples, detail, guidance)
            ps.samples = DecodedSamples(out.unbind())
            record(p, mode, strength, detail, guidance, tiled)
        except (ValueError, FileNotFoundError) as exc:
            print(f"[Steppe] Skipped: {exc}")
        except Exception:
            traceback.print_exc()
