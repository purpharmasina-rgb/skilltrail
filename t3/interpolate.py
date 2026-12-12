import glob, json, time, numpy as np, onnxruntime as ort
from PIL import Image
import cv2

MODEL = '/downloads/skillproof/models/rife47_ensemble_True_scale_1_sim.onnx'
src_files = sorted(glob.glob('frames/f*.png'))
print('input frames', len(src_files))
s = ort.InferenceSession(MODEL, providers=['CPUExecutionProvider'])

def load(p):
    return np.array(Image.open(p).convert('RGB')).astype(np.float32) / 255.0

def to_hwc(t):
    return np.clip(t[0], 0, 1).transpose(1, 2, 0)

def interp(a, b, t=0.5):
    x = a.transpose(2, 0, 1)[None].astype(np.float32)
    y = b.transpose(2, 0, 1)[None].astype(np.float32)
    o = s.run(None, {'img0': x, 'img1': y, 'timestep': np.array([t], np.float32)})[0]
    return to_hwc(o)

frames_in = [load(p) for p in src_files]
t0 = time.time()
out, mids, mid_idx, mid_pairs = [], [], [], []
for i in range(len(frames_in) - 1):
    out.append(frames_in[i])
    if i % 2 == 0:            # 1.5x: one in-between frame for every other pair
        m = interp(frames_in[i], frames_in[i + 1], 0.5)
        mid_idx.append(len(out)); mid_pairs.append(i)
        mids.append(m)
        out.append(m)
out.append(frames_in[-1])
infer_s = time.time() - t0
print('output frames', len(out), 'mids', len(mids), 'infer_s %.1f' % infer_s)

for i, f in enumerate(out):
    Image.fromarray((f * 255 + 0.5).astype(np.uint8)).save(f'out/o{i:03d}.png')

# ---- metrics -------------------------------------------------------------
def luma(f): return cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
def sharp(f): return float(cv2.Laplacian(luma(f), cv2.CV_64F).var())
def steps(fs):
    d = [float(np.abs(luma(fs[i + 1]).astype(np.float32) - luma(fs[i]).astype(np.float32)).mean()) for i in range(len(fs) - 1)]
    return d

d_in, d_out = steps(frames_in), steps(out)

def planet_radius(f):
    l = luma(f)
    _, th = cv2.threshold(l, 45, 255, cv2.THRESH_BINARY)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(th, 8)
    if n < 2: return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return float(np.sqrt(stats[k, cv2.CC_STAT_AREA] / np.pi))

r_out = [planet_radius(f) for f in out]
xs = np.arange(len(r_out))
coef = np.polyfit(xs, r_out, 1)
fit = np.polyval(coef, xs)
resid = np.abs(np.array(r_out) - fit)
d2 = np.diff(r_out, 2)

# warp/tear check: a real in-between should not invent edges neither neighbour has
def tear_pct(mid, a, b):
    gm = lambda f: cv2.magnitude(cv2.Sobel(luma(f), cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(luma(f), cv2.CV_64F, 0, 1, ksize=3))
    g, ga, gb = gm(mid), gm(a), gm(b)
    ref = np.maximum(ga, gb) + 4.0          # 4 grey levels of tolerance
    return float((g > ref * 1.5).mean() * 100)

tears, blend_tears = [], []
for idx, k in zip(mid_idx, mid_pairs):
    a, b = frames_in[k], frames_in[k + 1]
    mid = out[idx]
    blend = 0.5 * a + 0.5 * b
    tears.append(tear_pct(mid, a, b))
    blend_tears.append(tear_pct(blend, a, b))

sharp_mid = [sharp(out[i]) for i in mid_idx]
sharp_real = [sharp(f) for f in frames_in]

res = {
    'source_fps': 16, 'target_fps': 24, 'frames_in': len(frames_in), 'frames_out': len(out),
    'duration_in_s': round(len(frames_in) / 16, 3), 'duration_out_s': round(len(out) / 24, 3),
    'mids_generated': len(mids), 'inference_s': round(infer_s, 1),
    'per_pair_s': round(infer_s / len(mids), 2),
    'step_size_luma': {
        'input_16fps_mean': round(float(np.mean(d_in)), 3), 'input_16fps_max': round(float(np.max(d_in)), 3),
        'output_24fps_mean': round(float(np.mean(d_out)), 3), 'output_24fps_max': round(float(np.max(d_out)), 3),
        'output_p95': round(float(np.percentile(d_out, 95)), 3),
    },
    'planet_radius_px': {
        'first': round(r_out[0], 1), 'last': round(r_out[-1], 1),
        'max_abs_residual_from_linear': round(float(resid.max()), 2),
        'max_abs_2nd_difference': round(float(np.abs(d2).max()), 2),
        'monotonic': bool(np.all(np.diff(r_out) >= -0.5)),
    },
    'sharpness_mid_frames': round(float(np.mean(sharp_mid)), 1),
    'sharpness_real_frames': round(float(np.mean(sharp_real)), 1),
    'tear_pct_rife_mean': round(float(np.mean(tears)), 3),
    'tear_pct_rife_max': round(float(np.max(tears)), 3),
    'tear_pct_crossfade_control_mean': round(float(np.mean(blend_tears)), 3),
}
json.dump(res, open('metrics.json', 'w'), indent=2)
print(json.dumps(res, indent=2))
