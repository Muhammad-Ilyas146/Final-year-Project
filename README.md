# Text-to-Animation Generator (Final Year Project)

Final-year BS Computer Science project at Namal University, built with industry partner Sybrid: turn a text prompt into a short animated clip and export it as GIF or video.

## How it works

- **Base model:** Stable Diffusion 1.5 checkpoint `emilianJR/epiCRealism`
- **Motion:** AnimateDiff `MotionAdapter` from `wangfuyun/AnimateLCM`
- **Speed:** AnimateLCM LoRA + `LCMScheduler`, so a clip needs only ~10 denoising steps instead of 25-50
- **Memory:** VAE slicing and model CPU offload so it fits on a consumer GPU
- **Output:** frames exported to GIF, MP4, AVI and MOV

## Files

| File | What it is |
|---|---|
| `gui.py` | Streamlit app: preset or custom prompt, sliders for frames / guidance / steps, downloads in 4 formats |
| `app.py` | Simpler Streamlit app with negative prompt and seed controls, GIF + MP4 output |
| `Fyp_main.py` | Minimal script: one prompt in, `gla.gif` out |
| `Fyp_Gif.ipynb` | Notebook used during experimentation |

## Run it

```bash
pip install -r requirements.txt
streamlit run gui.py
```

A CUDA GPU is strongly recommended; the pipeline runs in float16.

## Example prompt

> A modern city skyline with tall skyscrapers and colorful lights, 4k, high resolution
