import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from itertools import combinations
import subprocess
import inspect

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, '..', 'eval_metrics'))

from fusion_model import FusionDeepfakeDetector, ASPLayer
import eval_metrics as em

# Cfg RC (Random Crop)
DATA_ROOT = r"data/raw/asvspoof2019/LA"
FEATURE_ROOT = r"data/features/asvspoof2019_la"
SEEDS = [27]
RESULT_FILE = os.path.join(current_dir, "randoncrop.txt")
TRAIN_BATCH = 32
EVAL_BATCH = 256
OUTPUT_BASE = "checkpoints_fusion_LA_RC"

class LADatasetFusionTestRC(Dataset):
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

def write_log_header():
    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        f.write("="*70 + "\n")
        f.write("                DEEPFAKE DETECTION PIPELINE LOG (randoncrop.txt)\n")
        f.write("="*70 + "\n\n")
        f.write("1. HYPERPARAMETERS VE AYARLAR\n")
        f.write("-" * 35 + "\n")
        f.write(f"- Dataset Root: {DATA_ROOT}\n")
        f.write(f"- Feature Root: {FEATURE_ROOT}\n")
        f.write(f"- Kullanilan Seed Degerleri: {SEEDS}\n")
        f.write(f"- Train Batch Size: {TRAIN_BATCH}\n")
        f.write(f"- Eval Batch Size: {EVAL_BATCH}\n")
        f.write("- Optimizer: Adam (weight_decay=1e-4)\n")
        f.write("- Learning Rate: 5e-5\n")
        f.write("- Scheduler: CosineAnnealingLR\n")
        f.write("- Hedef Metrikler: Dev Set Loss ve EER (Ikili Kayit)\n\n")

        f.write("2. MODEL YAGISI VE KATMAN BİLGİLERİ (Architecture)\n")
        f.write("-" * 55 + "\n")
        model = FusionDeepfakeDetector(input_dim=1024, num_classes=2, drop_prob=0.1)
        f.write("Model Genel Ciktisi:\n")
        f.write(str(model) + "\n\n")

        f.write("3. OZNITELIK (FEATURE) CIKARMA SARTLARI\n")
        f.write("-" * 40 + "\n")
        f.write("- Kullanilan Modeller: WavLM (Layer 6 ve Layer 10) + XLS-R (Layer 6 ve Layer 10)\n")
        f.write("- Oznitelik Boyutu: 1024\n")
        f.write("- Maksimum Kare Uzunlugu (Max Sequence Length): 200 frame\n")
        f.write("- Boyut Uyarlama: < 200 frame icin zero-padding, > 200 frame icin HIZALANMIS RASTGELE KIRPMA (Aligned Random Crop)\n\n")
        f.write("="*70 + "\n")
        f.write("                    TEST & ENSEMBLE SONUCLARI (EER %)\n")
        f.write("="*70 + "\n\n")

def run_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(">>> Baslangic bilgileri 'randoncrop.txt' dosyasina yazdiriliyor...")
    write_log_header()

    print("\n>>> Egitim Asamasi (Phase 1): train_la_rc.py calistiriliyor...")
    for seed in SEEDS:
        print(f"\n--- Model Egitimi Basliyor Seed: {seed} ---")
        subprocess.run(["python", os.path.join(current_dir, "train_la_rc.py"), "--seed", str(seed), "--batch_size", str(TRAIN_BATCH), "--learning_rate", "5e-5", "--output_dir", OUTPUT_BASE])

    print("\n>>> Test ve Ensemble Asamasi (Phase 2)")
    models = []
    for seed in SEEDS:
        dir_path = os.path.join(current_dir, f"{OUTPUT_BASE}_seed_{seed}_B16")
        if os.path.exists(dir_path):
            pth_files = [f for f in os.listdir(dir_path) if f.startswith("best_") and f.endswith(".pth")]
            for pth in pth_files:
                p = os.path.join(dir_path, pth)
                m = FusionDeepfakeDetector(input_dim=1024, num_classes=2, drop_prob=0.1).to(device)
                m.load_state_dict(torch.load(p, map_location=device, weights_only=False))
                m.eval()

                model_identifier = f"seed_{seed}_{pth.replace('.pth', '')}"
                models.append((model_identifier, m))
                print(f"Loaded {model_identifier}")
        else:
            print(f"Uyari: Model klasoru bulunamadi: {dir_path}")

    if not models:
        print("Test edilecek model bulunamadi!")
        return

    proto_path = os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
    if not os.path.exists(proto_path):
        proto_path = os.path.join(DATA_ROOT, "ASVspoof2019.LA.cm.eval.trl.txt")

    ds = LADatasetFusionTestRC(proto_path, FEATURE_ROOT)
    dl = DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False)

    scores_dict = {n: {} for n, _ in models}
    metadata = {}
    print("\nTekli (Single) analizler yurutuluyor...")
    with torch.no_grad():
        for f1, f2, f3, f4, _, fnames, keys in tqdm(dl):
            f1, f2, f3, f4 = f1.to(device), f2.to(device), f3.to(device), f4.to(device)
            for name, m in models:
                out = m(f1, f2, f3, f4)
                sc = torch.softmax(out, dim=1)[:, 0]
                for i, fn in enumerate(fnames):
                    scores_dict[name][fn] = sc[i].item()
                    metadata[fn] = keys[i]

    print("\nTekli model sonuclari ve Ensemble hesaplamalari randoncrop.txt dosyasina isleniyor...")
    with open(RESULT_FILE, "a", encoding="utf-8") as f:
        f.write("TEKLI SEED TEST SONUCLARI (SINGLE):\n")
        names = list(scores_dict.keys())
        for n in names:
            scs = np.array([scores_dict[n][fn] for fn in metadata.keys()])
            ks = np.array([metadata[fn] for fn in metadata.keys()])
            eer, _ = em.compute_eer(scs[ks=='bonafide'], scs[ks=='spoof'])
            f.write(f"  {n}: {eer*100:.4f}%\n")
            print(f"{n}: {eer*100:.4f}%")

        f.write("\nENSEMBLE KOMBINASYON TEST SONUCLARI:\n")
        for size in range(2, len(names)+1):
            for combo in combinations(names, size):
                avg = np.mean([[scores_dict[m][fn] for m in combo] for fn in metadata.keys()], axis=1)
                ks = np.array([metadata[fn] for fn in metadata.keys()])
                eer, _ = em.compute_eer(avg[ks=='bonafide'], avg[ks=='spoof'])
                f.write(f"  {'+'.join(combo)}: {eer*100:.4f}%\n")
                print(f"  {'+'.join(combo)}: {eer*100:.4f}%")

    print("\ntum islemler basariyla tamamlandi. Kontrol icin randoncrop.txt dosyasina bakabilirsiniz.")

if __name__ == "__main__":
    run_test()
