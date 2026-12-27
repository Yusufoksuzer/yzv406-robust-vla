# Üst sıra: modelin gördüğü (blur'lu) görüntü. Alt sıra: aynı anın blur uygulanmamış hali.
# Kullanım: python montaj_dual.py <rollout_dual çıktı klasörü> <çıktı.mp4>
import sys
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

cols = [("B1", "base"), ("B2-Camera", "camera expert"), ("B2-Blur", "blur expert"), ("TIES", "TIES merge"), ("B3-Joint", "joint")]
data = [np.load(f"{sys.argv[1]}/{m}.npz") for m, _ in cols]
seen, raw, ok = [d["seen"] for d in data], [d["raw"] for d in data], [bool(d["success"]) for d in data]
h, w = seen[0].shape[1:3]
top, mid, gap = 26, 24, 4
font, small = ImageFont.load_default(size=16), ImageFont.load_default(size=14)

def frame(i):
    im = Image.new("RGB", (5 * w + 4 * gap, top + h + mid + h), "black")
    d = ImageDraw.Draw(im)
    d.text((6, top + h + 4), "below: the same moment without blur (not seen by the model)", font=small, fill="white")
    for c, (_, label) in enumerate(cols):
        x, n = c * (w + gap), len(seen[c])
        done = i >= n - 1
        im.paste(Image.fromarray(seen[c][min(i, n - 1)]), (x, top))
        im.paste(Image.fromarray(raw[c][min(i, n - 1)]), (x, top + h + mid))
        d.text((x + 6, 4), label + ((" - SUCCESS" if ok[c] else " - FAIL") if done else ""), font=font,
               fill=("lime" if ok[c] else "red") if done else "white")
    return np.asarray(im)

frames = [frame(i) for i in range(max(map(len, seen)))]
frames += [frames[-1]] * 45
imageio.mimsave(sys.argv[2], frames, fps=30, macro_block_size=2)
print(frames[0].shape, len(frames), ok)
