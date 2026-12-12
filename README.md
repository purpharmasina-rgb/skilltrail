# Skilltrail

One page that says whether an AI skill still works today, on a real file, with the output kept.

Stars and last-commit dates say what people thought of a repo. They do not say it ran this week. This repo is the other thing: three skills, run on real inputs, pass or fail with the reason, and the artifact on the page so you can judge it yourself.

Published at **https://purpharmasina-rgb.github.io/skilltrail/** (GitHub Pages, default branch root).

## Edition 1, 12 Dec 2026

Run on 1 vCPU, 2 GB RAM, no GPU, CPU inference only. Python 3.10.12, onnxruntime 1.23.2.

| # | skill | tool | verdict | headline |
|---|-------|------|---------|----------|
| 01 | background removal | rembg 2.0.69, u2net | pass | 12 MP matte in 1.22 s, background at alpha 0, no specks |
| 02 | 480x832 frame to 1080 wide | Real-ESRGAN x4plus, ONNX | pass | Laplacian variance 161.2 vs 23.4 for a Lanczos resize, 115.5 s per frame |
| 03 | 16 fps to 24 fps | RIFE 4.7, ONNX | pass | 65 to 97 frames, radius deviation 0.93 px, 34.9 s total |

One build did not load and is recorded on the page rather than dropped:
`TheGuy444/Real-ESRGAN-ONNX` fails with `filesystem error: cannot get file size: No such file or directory [./model.data]`.

## What is in here

    index.html          the page, single file, no framework, no build step
    media/              the plates and both clips the page shows
    t1/                 rembg script and metrics
    t2/                 Real-ESRGAN scripts and metrics
    t3/                 RIFE script and metrics

`media/01` to `media/07` are SVG wrappers around the JPEG plates, and `media/08` and `media/09` carry the two clips as data URIs. The page loads with no external requests, and the repository stays small. The full-resolution outputs (the 3000 x 4000 RGBA matte, the 1920 x 3328 upscale, the frame sequences) stay on the machine that ran the tests.

Model weights are not committed. They are large and they come from the projects that made them:

- u2net: downloaded by rembg on first run
- `RealESRGAN_x4plus.onnx` from `julienkay/Real-ESRGAN-onnx`
- `rife47_ensemble_True_scale_1_sim.onnx` from `yuvraj108c/rife-onnx`

Upstream projects: `github.com/danielgatis/rembg` (MIT), `github.com/xinntao/Real-ESRGAN` (BSD-3-Clause), `github.com/hzwer/Practical-RIFE` (MIT).

## Reproduce a test

    pip install "rembg[cpu]" onnxruntime
    python3 t1/analyze.py          # writes output_nobg.png and metrics.json next to the input
    python3 t2/upscale.py          # writes out_x4.png, out_1080.png, baseline_1080.png
    python3 t3/interpolate.py      # writes out/*.png and metrics.json

Each script reads the input sitting next to it and writes its outputs back to the same folder. The inputs are not committed either: a 3000 x 4000 product photo and one frame of a 480 x 832 clip.

## What this edition does not prove

One file per claim, so three passes are three data points and not a success rate. CPU only. No license review for commercial use. No comparison against paid tools on the same file. Nothing about reliability over time: the next edition gets its own timestamp, and that is the point.

## Status

Edition 1 is published and dated 12 Dec 2026. The name is a working name until skilltrail.dev exists. The next edition gets its own timestamp, and that is the point.
