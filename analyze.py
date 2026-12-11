import json
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
import config

folder = config.DATA_DIR / "danbooru"


ds = load_dataset(str(folder), split="train+validation+test", columns=["image", "tags"])
print("Images:", len(ds))

# Tag names, keep only hair colours
info = json.load(open(folder / "tags.json", encoding="utf-8"))
names = info["names"]
hair = [n for n, g in zip(names, info["group"]) if g == "hair_colour"]
print("Hair colours:", len(hair), hair)

# Tags of all images: 1 = present, 0 = absent, -1 = tagger not sure
tags = np.array(ds["tags"])                    # table (images, 65)
h = tags[:, [names.index(c) for c in hair]]    # only the 11 hair colour columns

# How many colours each image has
print("Images with 0, 1, 2, 3... colours:", np.bincount((h == 1).sum(axis=1)))

# Keep images where one colour = 1 and the other 10 are surely 0
ok = ((h == 1).sum(axis=1) == 1) & ((h == 0).sum(axis=1) == len(hair) - 1)
label = h.argmax(axis=1)                        # class number = where the 1 is
counts = np.bincount(label[ok], minlength=len(hair))
for c, n in zip(hair, counts):
    print(c, n)
print("Minimum:", counts.min())

# Show 5 examples of each colour: one column = one colour
n = 5
fig, axes = plt.subplots(n, len(hair), figsize=(len(hair) * 1.2, n * 1.3))
for k, c in enumerate(hair):
    idx = np.flatnonzero(ok & (label == k))[:n]
    axes[0, k].set_title(c.replace("_hair", ""), fontsize=9)
    for j in range(n):
        axes[j, k].axis("off")
        if j < len(idx):
            axes[j, k].imshow(ds[int(idx[j])]["image"])
plt.tight_layout()
plt.show()   