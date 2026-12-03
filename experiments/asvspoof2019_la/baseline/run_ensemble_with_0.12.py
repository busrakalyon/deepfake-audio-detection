import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from itertools import combinations

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, '..', 'eval_metrics'))

from fusion_model import FusionDeepfakeDetector
import eval_metrics as em

# Cfg
DATA_ROOT = r"data/raw/asvspoof2019/LA"
FEATURE_ROOT = r"data/features/asvspoof2019_la"
SEEDS = [27, 666, 7777, 60006, 25]
RESULT_FILE = os.path.join(current_dir, "orijinal.txt")
EVAL_BATCH = 256
OUTPUT_BASE = "checkpoints_fusion_LA_B16"
EXTRA_MODEL_PATH = r"models/asvspoof2019/baseline/best_fusion_model_0.12.pth"
EXTRA_MODEL_NAME = "best_0.12"

class LADatasetFusionTest(Dataset):
    def __init__(self, protocol_path, feature_root, partition="eval", max_len=200):
        self.feature_root, self.partition, self.max_len = feature_root, partition, max_len
        df = pd.read_csv(protocol_path, sep=r'\s+', header=None, names=['speaker_id', 'audio_file_name', 'system_id', '-', 'key'])
        self.files, self.labels, self.keys = df['audio_file_name'].values, df['key'].apply(lambda x: 1 if x == 'spoof' else 0).values, df['key'].values

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        paths = [
            os.path.join(self.feature_root, f"Layer6/wavlm/{self.partition}/{fname}.pt"),
            os.path.join(self.feature_root, f"Layer10/wavlm/{self.partition}/{fname}.pt"),
            os.path.join(self.feature_root, f"Layer6/xls-r/{self.partition}/{fname}.pt"),
            os.path.join(self.feature_root, f"Layer10/xls-r/{self.partition}/{fname}.pt")
        ]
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
    models = []

    # 1. Load the extra model
    if os.path.exists(EXTRA_MODEL_PATH):
        m = FusionDeepfakeDetector(input_dim=1024, num_classes=2, drop_prob=0.1).to(device)
        checkpoint = torch.load(EXTRA_MODEL_PATH, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            m.load_state_dict(checkpoint['model_state_dict'])
        elif isinstance(checkpoint, dict) and 'model' in checkpoint:
            m.load_state_dict(checkpoint['model'])
        else:
            m.load_state_dict(checkpoint)
        m.eval()
        models.append((EXTRA_MODEL_NAME, m))
        print(f"Bassarili: Ekstra model yuklendi ({EXTRA_MODEL_NAME})")
    else:
        print(f"HATA: Ekstra model bulunamadi at {EXTRA_MODEL_PATH}")
        return

    # 2. Load the seed models
    for seed in SEEDS:
        p = os.path.join(current_dir, f"{OUTPUT_BASE}_seed_{seed}_B16", "best_fusion_model_LA.pth")
        if os.path.exists(p):
            m = FusionDeepfakeDetector(input_dim=1024, num_classes=2, drop_prob=0.1).to(device)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=False))
            m.eval()
            models.append((f"seed_{seed}", m))
            print(f"Bassarili: Seed model yuklendi (seed_{seed})")
        else:
            print(f"Uyari: Model dosyasi bulunamadi: {p}")

    proto_path = os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
    if not os.path.exists(proto_path):
        proto_path = os.path.join(DATA_ROOT, "ASVspoof2019.LA.cm.eval.trl.txt")

    ds = LADatasetFusionTest(proto_path, FEATURE_ROOT)
    dl = DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False)

    scores_dict = {n: {} for n, _ in models}
    metadata = {}
    print("\nModeller uzerinden tahminler olusturuluyor...")
    with torch.no_grad():
        for f1, f2, f3, f4, _, fnames, keys in tqdm(dl):
            f1, f2, f3, f4 = f1.to(device), f2.to(device), f3.to(device), f4.to(device)
            for name, m in models:
                out = m(f1, f2, f3, f4)
                sc = torch.softmax(out, dim=1)[:, 0]
                for i, fn in enumerate(fnames):
                    scores_dict[name][fn] = sc[i].item()
                    metadata[fn] = keys[i]

    print("\nSonuclar orijinal.txt dosyasina ekleniyor...")
    with open(RESULT_FILE, "a", encoding="utf-8") as f:
        f.write("\n\n" + "="*70 + "\n")
        f.write("        0.12 MODELI MERKEZLI YENI ENSEMBLE KOMBİNASYONLARI\n")
        f.write("="*70 + "\n\n")
        f.write("SADECE 0.12 MODELININ KENDI SONUCU:\n")

        # Calculate exactly best_0.12
        scs = np.array([scores_dict[EXTRA_MODEL_NAME][fn] for fn in metadata.keys()])
        ks = np.array([metadata[fn] for fn in metadata.keys()])
        eer, _ = em.compute_eer(scs[ks=='bonafide'], scs[ks=='spoof'])
        f.write(f"  {EXTRA_MODEL_NAME}: {eer*100:.4f}%\n")
        print(f"TEKLI -> {EXTRA_MODEL_NAME}: {eer*100:.4f}%")

        f.write("\nHICBIR KOMBİNASYON EKSIK OLMADAN, ICINDE KESINLIKLE 0.12'NIN OLDUGU ENSEMBLE TESTLERI:\n")

        seed_names = [f"seed_{s}" for s in SEEDS if f"seed_{s}" in scores_dict]

        for size in range(1, len(seed_names)+1):
            for combo in combinations(seed_names, size):
                # The combination is combo + best_0.12
                # e.g best_0.12 + seed_27
                full_combo = list(combo) + [EXTRA_MODEL_NAME]

                avg = np.mean([[scores_dict[n][fn] for n in full_combo] for fn in metadata.keys()], axis=1)
                ks = np.array([metadata[fn] for fn in metadata.keys()])
                eer, _ = em.compute_eer(avg[ks=='bonafide'], avg[ks=='spoof'])

                combo_str = "+".join(full_combo)
                f.write(f"  {combo_str}: {eer*100:.4f}%\n")
                print(f"ENSEMBLE -> {combo_str}: {eer*100:.4f}%")

if __name__ == "__main__":
    run_test()
