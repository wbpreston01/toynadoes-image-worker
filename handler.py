# handler.py — Toynadoes Studio OWNED still-image worker (RunPod Serverless).
#
# Generates a single high-quality still image from a text prompt using FLUX.1-dev
# (Black Forest Labs) via diffusers — the best open-weight image model. NO external
# image vendor (no DALL-E / Midjourney). This is the owned image engine for both
# Toynadoes Studio and Will AI OS (slide images).
#
# Job contract (the app's lib/providers/image.ts must match):
#   Request:  { "input": {
#       "prompt": "...",                # required
#       "negative_prompt": "...",       # optional
#       "width": 1024, "height": 1024,  # optional (multiples of 16; <=1536)
#       "steps": 28,                    # optional (FLUX.1-dev ~28-50)
#       "guidance": 3.5,                # optional (FLUX guidance)
#       "seed": 12345                   # optional
#   }}
#   Response (status output): { "image": "<base64 png>", "seed": 123, "width":..,"height":.. }
#
# Weights: FLUX.1-dev (~24GB). Bake into the image OR mount a RunPod network volume
# at /runpod-volume and set HF_HOME there (recommended — keeps image small, fast
# cold starts). Needs a GPU with >=24GB (e.g. A5000/4090/L40S/A100). FLUX.1-dev is
# gated on Hugging Face: accept its license and provide HF_TOKEN so it can download.
#
# Docs: https://github.com/runpod/runpod-python  ·  https://huggingface.co/black-forest-labs/FLUX.1-dev

import base64
import io
import os
import random

import runpod

_pipe = None


def _load():
    """Lazy-load the FLUX pipeline once per warm worker."""
    global _pipe
    if _pipe is not None:
        return _pipe
    import torch
    from diffusers import FluxPipeline

    model_id = os.environ.get("IMAGE_MODEL", "black-forest-labs/FLUX.1-dev")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    _pipe = FluxPipeline.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, token=token
    )
    _pipe = _pipe.to("cuda")
    # Save VRAM on smaller cards; harmless on big ones.
    try:
        _pipe.enable_model_cpu_offload()
    except Exception:
        pass
    return _pipe


def _dims(w, h):
    def clamp(v, d):
        try:
            v = int(v)
        except Exception:
            v = d
        v = max(256, min(1536, v))
        return v - (v % 16)
    return clamp(w, 1024), clamp(h, 1024)


def handler(job):
    job_input = job.get("input", {}) or {}
    prompt = (job_input.get("prompt") or "").strip()
    if not prompt:
        return {"error": "No prompt provided."}

    width, height = _dims(job_input.get("width", 1024), job_input.get("height", 1024))
    steps = int(job_input.get("steps", 28) or 28)
    guidance = float(job_input.get("guidance", 3.5) or 3.5)
    seed = job_input.get("seed")
    if seed is None:
        seed = random.randint(0, 2**31 - 1)

    try:
        import torch
        pipe = _load()
        gen = torch.Generator("cuda").manual_seed(int(seed))
        result = pipe(
            prompt=prompt,
            negative_prompt=job_input.get("negative_prompt") or None,
            width=width, height=height,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
        )
        img = result.images[0]
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return {"image": b64, "seed": int(seed), "width": width, "height": height}
    except Exception as e:
        return {"error": f"image generation failed: {e}"}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
