import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--vol", type=str, required=True, help="Path to volume .npy file")
parser.add_argument("--save_dir", type=str, default="vis_slices", help="Directory to save png slices")
args = parser.parse_args()

vol_path = args.vol
save_dir = args.save_dir

if not os.path.exists(vol_path):
    raise FileNotFoundError(f"Volume file not found: {vol_path}")

os.makedirs(save_dir, exist_ok=True)

vol = np.load(vol_path)

print("Volume path:", vol_path)
print("Volume shape:", vol.shape)
print("Value range:", vol.min(), vol.max())

vol = vol.astype(np.float32)
vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)

# 挑几层保存
depth = vol.shape[0]
indices = sorted(set([
    depth // 8,
    depth // 4,
    depth // 2,
    depth * 3 // 4,
    depth * 7 // 8
]))

for i in indices:
    plt.figure(figsize=(6, 6))
    plt.imshow(vol[i], cmap="gray")
    plt.title(f"slice_{i}")
    plt.axis("off")
    save_path = os.path.join(save_dir, f"slice_{i}.png")
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"Saved: {save_path}")

print(f"Done. PNG slices saved to: {save_dir}")