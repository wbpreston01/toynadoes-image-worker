# Toynadoes Studio — owned still-image worker (FLUX.1-dev)

The owned image engine. Generates a single high-quality still from a text prompt
using **FLUX.1-dev** (best open-weight image model), on a RunPod serverless GPU —
same pattern as the LTX (video), Wan (i2v), and audio workers. No DALL·E/Midjourney.

It powers **Toynadoes Studio's** still-image feature and is what **Will AI OS** calls
to put real images on each slide (instead of ChatGPT).

## Deploy (same as your other workers)

1. Push this `worker-image/` folder to a GitHub repo (e.g. `toynadoes-image-worker`).
2. RunPod → Serverless → New Endpoint → from GitHub repo → this Dockerfile.
   - GPU: **24 GB+** (RTX 4090 / A5000 / L40S / A100).
   - Container disk: **30 GB** (not the 5 GB default).
   - Env: `HF_TOKEN` = your Hugging Face token (FLUX.1-dev is gated — accept its
     license at huggingface.co/black-forest-labs/FLUX.1-dev first).
   - Recommended: attach a Network Volume and the image caches weights to
     `/runpod-volume/hf` (set by `HF_HOME`) so cold starts are fast.
3. Copy the endpoint ID into the app's `.env.local`:
   `SELFHOST_IMAGE_ENDPOINT_ID=<id>` (RUNPOD_API_KEY is already there).

## Job contract

Request `{ "input": { "prompt", "negative_prompt"?, "width"?, "height"?, "steps"?,
"guidance"?, "seed"? } }` → output `{ "image": "<base64 png>", "seed", "width", "height" }`.

The app side is `lib/providers/image.ts`.
