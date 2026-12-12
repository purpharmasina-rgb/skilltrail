import json, numpy as np, cv2
from PIL import Image, ImageDraw

tool = np.array(Image.open('out_1080.png'))
base = np.array(Image.open('baseline_1080.png'))
x4 = np.array(Image.open('out_x4.png'))
src = np.array(Image.open('input_frame.png').convert('RGB'))
h, w = src.shape[:2]

# --- tile seam check on the x4 output: gradient energy per column/row at tile boundaries
g = cv2.cvtColor(x4, cv2.COLOR_RGB2GRAY).astype(np.float32)
gx = np.abs(np.diff(g, axis=1)).mean(axis=0)
gy = np.abs(np.diff(g, axis=0)).mean(axis=1)
bounds_x = [176*4*k for k in (1,2) if 176*4*k < gx.size]
bounds_y = [176*4*k for k in (1,2,3,4) if 176*4*k < gy.size]
def ratio(prof, b, r=3):
    if b-r < 0 or b+r+1 > prof.size: return None
    nb = np.r_[prof[b-r-2:b-r], prof[b+r+1:b+r+3]]
    return round(float(prof[b-r:b+r].mean() / max(nb.mean(), 1e-6)), 3)
seams = {'columns': {str(b): ratio(gx, b) for b in bounds_x},
         'rows': {str(b): ratio(gy, b) for b in bounds_y}}

# --- limb crop, same region in both 1080-wide images
l = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
row = l.shape[0]//2
xs = np.where(l[row] > 45)[0]
x_edge = int(xs.max()); sc = 1080/w
cx, cy = int(x_edge*sc), int(row*sc)
cw = 220
x0 = max(0, min(1080-cw, cx-cw//2)); y0 = max(0, min(tool.shape[0]-cw, cy-cw//2))
crops = []
for name, img in (('Lanczos 480 -> 1080', base), ('Real-ESRGAN x4 -> 1080', tool)):
    c = img[y0:y0+cw, x0:x0+cw]
    c = cv2.resize(c, (cw*2, cw*2), interpolation=cv2.INTER_NEAREST)
    im = Image.fromarray(c)
    d = ImageDraw.Draw(im); d.rectangle([0,0,cw*2-1,22], fill=(0,0,0)); d.text((6,6), name, fill=(255,255,255))
    crops.append(im)
strip = Image.new('RGB', (cw*2*2+8, cw*2), (12,12,14))
for i, c in enumerate(crops): strip.paste(c, (i*(cw*2+8), 0))
strip.save('strip_limb_2x.png')

full = Image.new('RGB', (1080+8+1080, tool.shape[0]), (12,12,14))
full.paste(Image.fromarray(base), (0,0)); full.paste(Image.fromarray(tool), (1088,0))
full.resize((full.width//2, full.height//2), Image.LANCZOS).save('strip_full.png')

json.dump({'seam_gradient_ratio': seams, 'crop': [x0, y0, cw], 'limb_px_source': [x_edge, row]},
          open('visuals.json','w'), indent=2)
print(json.dumps({'seam_gradient_ratio': seams, 'crop': [x0,y0,cw]}, indent=2))
