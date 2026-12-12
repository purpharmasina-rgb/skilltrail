import json, numpy as np
from PIL import Image

im = Image.open('output_nobg.png')
arr = np.array(im)
a = arr[:, :, 3].astype(np.float32)
rgb = arr[:, :, :3].astype(np.float32)
h, w = a.shape
res = {'image': f'{w}x{h}', 'pixels': int(h * w)}

res['alpha_opaque_pct'] = round(float((a == 255).mean() * 100), 3)
res['alpha_semi_pct'] = round(float(((a > 0) & (a < 255)).mean() * 100), 3)
res['alpha_clear_pct'] = round(float((a == 0).mean() * 100), 3)

corners = {'top_left': (0, 0, 300, 300), 'top_right': (w - 300, 0, w, 300),
           'bottom_left': (0, h - 300, 300, h), 'bottom_right': (w - 300, h - 300, w, h)}
res['corner_mean_alpha'] = {k: round(float(a[y0:y1, x0:x1].mean()), 2) for k, (x0, y0, x1, y1) in corners.items()}

# white fringe: composite the cutout on pure black; a white studio background leaves a bright rim
comp = rgb * (a[:, :, None] / 255.0)
luma = comp.mean(axis=2)
edge = (a > 10) & (a < 250)
res['edge_pixels'] = int(edge.sum())
res['edge_mean_luma_on_black'] = round(float(luma[edge].mean()), 2) if edge.any() else None
# subject interior should stay clean: how bright is the subject interior
interior = a == 255
res['interior_mean_luma'] = round(float(luma[interior].mean()), 2)

# stray specks: connected components of the mask
import cv2
mask = (a > 127).astype(np.uint8)
n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
areas = sorted(stats[1:, cv2.CC_STAT_AREA], reverse=True)
res['mask_components'] = int(n - 1)
res['largest_component_px'] = int(areas[0]) if areas else 0
res['components_over_100px'] = int(sum(1 for x in areas if x > 100))
res['speck_px_total'] = int(sum(x for x in areas[1:]))

# coverage check: does the shirt survive intact? subject bbox vs full image
ys, xs = np.where(a > 127)
res['subject_bbox'] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
res['subject_bbox_pct_of_frame'] = [round(float((xs.max() - xs.min()) / w * 100), 1),
                                    round(float((ys.max() - ys.min()) / h * 100), 1)]

# preview: cutout on dark background at review size + alpha channel
small = im.resize((600, 800), Image.LANCZOS)
bg = Image.new('RGB', small.size, (18, 18, 20))
bg.paste(small, (0, 0), small)
bg.save('preview_on_dark.png')
Image.fromarray(a.astype(np.uint8)).resize((600, 800), Image.LANCZOS).save('preview_alpha.png')
json.dump(res, open('metrics.json', 'w'), indent=2)
print(json.dumps(res, indent=2))
