import os
import torch
from tqdm import tqdm

feature_dir = r"data/features/asvspoof2019_la"

corrupted_count = 0

for layer in ["Layer6", "Layer10"]:
    dir_path = os.path.join(feature_dir, layer, "xls-r", "eval")
    if not os.path.exists(dir_path):
        continue

    files = os.listdir(dir_path)
    for f in tqdm(files, desc=f"Checking {layer} xls-r eval"):
        p = os.path.join(dir_path, f)

        # Check size first (extremely fast, corrupted file is usually < 100KB or 0 bytes)
        # Expected size is ~409KB
        if os.path.getsize(p) < 300000:
            os.remove(p)
            corrupted_count += 1
            print(f"Deleted small/corrupted file: {p}")
            continue

        try:
            torch.load(p, map_location='cpu', weights_only=True)
        except Exception:
            os.remove(p)
            print(f"Deleted unreadable file: {p}")
            corrupted_count += 1

print(f"Total corrupted files deleted: {corrupted_count}")
