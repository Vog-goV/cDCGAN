import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from datasets import load_dataset
import config

folder = config.DATA_DIR / "danbooru"

ds = load_dataset(str(folder), split="train+validation+test", columns=["image", "tags"])
print(f"Images: {len(ds)}")

names = json.load(open(folder / "tags.json", encoding="utf-8"))["names"]
tags = np.array(ds["tags"])
h = tags[:, [names.index(c) for c in config.CLASSES]]

ok = ((h == 1).sum(axis=1) == 1) & ((h == 0).sum(axis=1) == len(config.CLASSES) - 1)
label = h.argmax(axis=1) 

rng = np.random.default_rng(config.SEED)
chosen = []
for k in range(len(config.CLASSES)):
    idx = np.flatnonzero(ok & (label == k))
    chosen.append(rng.choice(idx, size=config.PER_CLASS, replace=False))
chosen = np.concatenate(chosen)
y = label[chosen]
print("Chosen:", len(chosen), "per class:", np.bincount(y))

size = config.IMG_SIZE
x = np.zeros((len(chosen), size, size, 3), dtype=np.uint8)
for n, i in enumerate(chosen):
    img = ds[int(i)]["image"].convert("RGB")
    x[n] = np.asarray(img.resize((size, size), Image.Resampling.LANCZOS))
    if n % 5000 == 0:
        print(f"{n} / {len(chosen)}")

config.DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
np.savez(config.DATA_FILE, x=x, y=y)
print("Saved:", config.DATA_FILE, "x", x.shape, "y", y.shape)

n = 6
fig, axes = plt.subplots(n, len(config.CLASSES), figsize=(len(config.CLASSES) * 1.1, n * 1.2))
for k, c in enumerate(config.CLASSES):
    axes[0, k].set_title(c.replace("_hair", ""), fontsize=9)
    for j, i in enumerate(np.flatnonzero(y == k)[:n]):
        axes[j, k].imshow(x[i])
for ax in axes.flat:
    ax.axis("off")
plt.tight_layout()
plt.show()