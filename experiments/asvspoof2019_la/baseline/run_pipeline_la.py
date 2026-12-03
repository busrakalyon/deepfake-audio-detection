import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from itertools import combinations
import subprocess

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, '..', 'eval_metrics'))

from fusion_model import FusionDeepfakeDetector
import eval_metrics as em

# Cfg B16
DATA_ROOT = r"data/raw/asvspoof2019/LA"
FEATURE_ROOT = r"data/features/asvspoof2019_la"
SEEDS = [27, 666, 7777, 60006, 25]
RESULT_FILE = os.path.join(current_dir, "la_seeds_ensemble_results_B16.txt")
TRAIN_BATCH = 16
EVAL_BATCH = 256
OUTPUT_BASE = "checkpoints_fusion_LA_B16"

class LADatasetFusionTest(Dataset):
    def __init__(self, protocol_path, feature_root, partition="eval", max_len=200):
        self.feature_root, self.partition, self.max_len = feature_root, partition, max_len
        df = pd.read_csv(protocol_path, sep=r'\s+', header=None, names=['speaker_id', 'audio_file_name', 'system_id', '-', 'key'])
        self.files, self.labels, self.keys = df['audio_file_name'].values, df['key'].apply(lambda x: 1 if x == 'spoof' else 0).values, df['key'].values

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        paths = [os.path.join(self.feature_root, f"Layer{l}/{m}/{self.partition}/{fname}.pt") for l, m in [(6, "wavlm"), (10, "wavlm"), (6, "xls-r"), (10, "xls-r")]]
        feats = []
        for p in paths:
            if not os.path.exists(p): p = p.replace(".pt", ".flac.pt")
            f = torch.load(p, weights_only=False)['feature']
            if f.dim() == 3: f = f.squeeze(0)
            if f.shape[0] > self.max_len: f = f[(f.shape[0]-self.max_len)//2 : (f.shape[0]-self.max_len)//2 + self.max_len]
            elif f.shape[0] < self.max_len: f = torch.cat([f, torch.zeros(self.max_len - f.shape[0], f.shape[1])], dim=0)
            feats.append(f)
        return feats[0], feats[1], feats[2], feats[3], torch.tensor(self.labels[idx]), fname, self.keys[idx]

def run_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(">>> Phase 1: Fine-Tuning Training (B16, LR 5e-5, No Autocast)")
    for seed in SEEDS:
        print(f"\n--- Seed: {seed} ---")
        subprocess.run(["python", os.path.join(current_dir, "train_la.py"), "--seed", str(seed), "--batch_size", str(TRAIN_BATCH), "--learning_rate", "5e-5", "--output_dir", OUTPUT_BASE])

    print("\n>>> Phase 2: Inference & Ensemble")
    models = []
    for seed in SEEDS:
        p = os.path.join(current_dir, f"{OUTPUT_BASE}_seed_{seed}", "best_fusion_model_LA.pth")
        if os.path.exists(p):
            m = FusionDeepfakeDetector(input_dim=1024, num_classes=2, drop_prob=0.1).to(device)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=False))
            m.eval()
            models.append((f"seed_{seed}", m))

    if not models: return

    ds = LADatasetFusionTest(os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"), FEATURE_ROOT)
    dl = DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False)

    scores_dict = {n: {} for n, _ in models}
    metadata = {}
    with torch.no_grad():
        for f1, f2, f3, f4, _, fnames, keys in tqdm(dl):
            f1, f2, f3, f4 = f1.to(device), f2.to(device), f3.to(device), f4.to(device)
            for name, m in models:
                out = m(f1, f2, f3, f4)
                sc = torch.softmax(out, dim=1)[:, 0]
                for i, fn in enumerate(fnames):
                    scores_dict[name][fn] = sc[i].item()
                    metadata[fn] = keys[i]

    with open(RESULT_FILE, "w") as f:
        f.write("B16 + LR5e-5 + FLOAT32 RESULTS\n\nSINGLE:\n")
        names = list(scores_dict.keys())
        for n in names:
            scs = np.array([scores_dict[n][fn] for fn in metadata.keys()])
            ks = np.array([metadata[fn] for fn in metadata.keys()])
            eer, _ = em.compute_eer(scs[ks=='bonafide'], scs[ks=='spoof'])
            f.write(f"  {n}: {eer*100:.4f}%\n")
            print(f"{n}: {eer*100:.4f}%")

        f.write("\nENSEMBLE:\n")
        for size in range(2, len(names)+1):
            for combo in combinations(names, size):
                avg = np.mean([[scores_dict[m][fn] for m in combo] for fn in metadata.keys()], axis=1)
                ks = np.array([metadata[fn] for fn in metadata.keys()])
                eer, _ = em.compute_eer(avg[ks=='bonafide'], avg[ks=='spoof'])
                f.write(f"  {'+'.join(combo)}: {eer*100:.4f}%\n")
                print(f"  {'+'.join(combo)}: {eer*100:.4f}%")

if __name__ == "__main__":
    run_test()
