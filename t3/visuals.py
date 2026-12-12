import glob, json, numpy as np, cv2
from PIL import Image, ImageDraw

def luma(f): return cv2.cvtColor((f*255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

src = sorted(glob.glob('frames/f*.png'))
# fastest-moving pair (largest mean luma step) so the in-between has real work to do
def step(i):
    a = np.array(Image.open(src[i]).convert('RGB')).astype(np.float32)/255
    b = np.array(Image.open(src[i+1]).convert('RGB')).astype(np.float32)/255
    return float(np.abs(luma(a)-luma(b)).mean())
steps = [step(i) for i in range(0, len(src)-1, 2)]
k = 2*int(np.argmax(steps))
print('picked pair', k, k+1, 'step %.3f' % max(steps))

A = np.array(Image.open(src[k]).convert('RGB')).astype(np.float32)/255
B = np.array(Image.open(src[k+1]).convert('RGB')).astype(np.float32)/255
# the matching mid frame sits at output index k+1+k//2
mid_i = k + 1 + k//2
M = np.array(Image.open(f'out/o{mid_i:03d}.png').convert('RGB')).astype(np.float32)/255

# limb crop: rightmost planet pixel at mid height on frame A
l = luma(A); row = l.shape[0]//2
xs = np.where(l[row] > 45)[0]
x_edge = int(xs.max()) if len(xs) else l.shape[1]//2
y_edge = row
cw = 200
x0 = max(0, min(l.shape[1]-cw, x_edge-100)); y0 = max(0, min(l.shape[0]-cw, y_edge-100))
print('limb at', x_edge, y_edge, 'crop', x0, y0)

tiles = []
for name, img in (('real %d' % (k+1), A), ('RIFE mid', M), ('real %d' % (k+2), B)):
    c = (img[y0:y0+cw, x0:x0+cw]*255+0.5).astype(np.uint8)
    c = cv2.resize(c, (cw*2, cw*2), interpolation=cv2.INTER_NEAREST)
    im = Image.fromarray(c)
    d = ImageDraw.Draw(im); d.rectangle([0,0,cw*2-1,22], fill=(0,0,0)); d.text((6,6), name, fill=(255,255,255))
    tiles.append(im)
strip = Image.new('RGB', (cw*2*3+16, cw*2), (12,12,14))
for i, t in enumerate(tiles): strip.paste(t, (i*(cw*2+8), 0))
strip.save('strip_mid_frames.png')
json.dump({'pair': [k+1, k+2], 'mid_output_index': mid_i, 'crop': [x0, y0, cw], 'limb_px': [x_edge, y_edge]},
          open('visuals.json','w'), indent=2)
print('wrote strip_mid_frames.png')
