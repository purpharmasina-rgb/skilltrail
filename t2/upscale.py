import json, time, numpy as np, onnxruntime as ort
from PIL import Image
import cv2

MODEL = '/downloads/skillproof/models/RealESRGAN_x4plus.onnx'
TILE, OVERLAP = 192, 16
S = 4

def laplacian_var(img_rgb):
    luma = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(luma, cv2.CV_64F).var())

def run_tiled(sess, x):
    # x: float32 HxWx3 in 0..1
    h, w = x.shape[:2]
    out = np.zeros((h * S, w * S, 3), np.float32)
    in_name = sess.get_inputs()[0].name
    step = TILE - OVERLAP
    tiles = 0
    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            y1, x1 = min(y0 + TILE, h), min(x0 + TILE, w)
            if y1 - y0 < 32 or x1 - x0 < 32:
                continue
            patch = x[y0:y1, x0:x1]
            blob = patch.transpose(2, 0, 1)[None].astype(np.float32)
            y = sess.run(None, {in_name: blob})[0][0].transpose(1, 2, 0)
            y = np.clip(y, 0, 1)
            # crop the overlap off the interior edges of the tile
            cy0 = OVERLAP // 2 if y0 > 0 else 0
            cx0 = OVERLAP // 2 if x0 > 0 else 0
            cy1 = (y1 - y0) - (OVERLAP // 2 if y1 < h else 0)
            cx1 = (x1 - x0) - (OVERLAP // 2 if x1 < w else 0)
            out[(y0 + cy0) * S:(y0 + cy1) * S, (x0 + cx0) * S:(x0 + cx1) * S] = \
                y[cy0 * S:cy1 * S, cx0 * S:cx1 * S]
            tiles += 1
    return out, tiles

src = np.array(Image.open('input_frame.png').convert('RGB'))
h, w = src.shape[:2]
x = src.astype(np.float32) / 255.0

t0 = time.time()
sess = ort.InferenceSession(MODEL, providers=['CPUExecutionProvider'],
                            sess_options=ort.SessionOptions())
t_load = time.time() - t0
t1 = time.time()
out, tiles = run_tiled(sess, x)
t_infer = time.time() - t1

out_u8 = (out * 255.0 + 0.5).astype(np.uint8)
Image.fromarray(out_u8).save('out_x4.png')

# 1080-wide versions: the tool's x4 result brought down, vs a plain resample of the source
target_w = 1080
target_h = round(h * target_w / w)
esr_1080 = np.array(Image.fromarray(out_u8).resize((target_w, target_h), Image.LANCZOS))
base_1080 = np.array(Image.fromarray(src).resize((target_w, target_h), Image.LANCZOS))
base_x4 = np.array(Image.fromarray(src).resize((w * S, h * S), Image.LANCZOS))
Image.fromarray(esr_1080).save('out_1080.png')
Image.fromarray(base_1080).save('baseline_1080.png')

res = {
    'source': f'{w}x{h}',
    'tool_output': f'{w*S}x{h*S}',
    'delivered': f'{target_w}x{target_h}',
    'tiles': tiles, 'tile_px': TILE, 'overlap_px': OVERLAP,
    'model_load_s': round(t_load, 2), 'inference_s': round(t_infer, 2),
    'sharpness_laplacian_var': {
        'at_1080_tool': round(laplacian_var(esr_1080), 1),
        'at_1080_lanczos_baseline': round(laplacian_var(base_1080), 1),
        'at_1920_tool_x4': round(laplacian_var(out_u8), 1),
        'at_1920_lanczos_baseline': round(laplacian_var(base_x4), 1),
    },
}
for k in ('at_1080', 'at_1920'):
    a = res['sharpness_laplacian_var'][f'{k}_tool' + ('_x4' if k == 'at_1920' else '')]
    b = res['sharpness_laplacian_var'][f'{k}_lanczos_baseline']
    res['sharpness_laplacian_var'][f'{k}_gain_pct'] = round((a / b - 1) * 100, 1)

# 1:1 crops for the page: planet limb detail, 200x200 from the same region
cx, cy = int(target_w * 0.55), int(target_h * 0.35)
for name, img in (('crop_tool', esr_1080), ('crop_baseline', base_1080)):
    c = img[cy:cy + 220, cx:cx + 220]
    Image.fromarray(c).resize((440, 440), Image.NEAREST).save(f'{name}.png')

json.dump(res, open('metrics.json', 'w'), indent=2)
print(json.dumps(res, indent=2))
