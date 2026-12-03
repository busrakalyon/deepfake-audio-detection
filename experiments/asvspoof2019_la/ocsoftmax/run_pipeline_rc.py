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
import glob

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, '..', 'eval_metrics'))

from fusion_model import FusionDeepfakeDetector
import eval_metrics as em
from dataset_la import LADatasetFusion

DATA_ROOT = r"data/raw/asvspoof2019/LA"
FEATURE_ROOT = r"data/features/asvspoof2019_la"
SEEDS = [27]
RESULT_FILE = os.path.join(current_dir, "randomcrop.txt")
TRAIN_BATCH = 32
EVAL_BATCH = 256
OUTPUT_BASE = "checkpoints_orijinal_OC_LA_RC"

class LADatasetFusionTest(Dataset):
    def __init__(self, protocol_path, feature_root, max_len=200):
        self.feature_root = feature_root
        self.max_len = max_len
        df = pd.read_csv(protocol_path, sep=r'\s+', header=None, names=['speaker_id', 'audio_file_name', 'system_id', '-', 'key'])
        self.files = df['audio_file_name'].values
        self.labels = df['key'].apply(lambda x: 1 if x == 'spoof' else 0).values

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        file_name = self.files[idx]
        label = self.labels[idx]
        v_w6 = os.path.join(self.feature_root, "Layer6", "wavlm", "eval", file_name + '.pt')
        v_w10 = os.path.join(self.feature_root, "Layer10", "wavlm", "eval", file_name + '.pt')
        v_x6 = os.path.join(self.feature_root, "Layer6", "xls-r", "eval", file_name + '.pt')
        v_x10 = os.path.join(self.feature_root, "Layer10", "xls-r", "eval", file_name + '.pt')

        try:
            def lf(p): return torch.load(p, weights_only=False)['feature']
            f1, f2, f3, f4 = lf(v_w6), lf(v_w10), lf(v_x6), lf(v_x10)

            def pad(f):
                if f.dim() == 3: f = f.squeeze(0)
                # Bütün testler Merkezi Kırpma (Center Crop)
                if f.shape[0] > self.max_len: f = f[(f.shape[0]-self.max_len)//2 : (f.shape[0]-self.max_len)//2 + self.max_len]
                elif f.shape[0] < self.max_len: f = torch.cat([f, torch.zeros(self.max_len - f.shape[0], f.shape[1])], dim=0)
                return f

            f1, f2, f3, f4 = pad(f1), pad(f2), pad(f3), pad(f4)
        except Exception:
            f1, f2, f3, f4 = [torch.zeros((self.max_len, 1024))] * 4

        return f1, f2, f3, f4, torch.tensor(label, dtype=torch.long), file_name

def write_log_header():
    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        f.write("="*70 + "\n")
        f.write("        ORIJINAL MIMARI + OC-SOFTMAX DEEPFAKE PIPELINE LOG (RC)\n")
        f.write("="*70 + "\n\n")
        f.write("1. HYPERPARAMETERS VE AYARLAR\n")
        f.write("-" * 35 + "\n")
        f.write(f"- Kullanilan Seed Degerleri: {SEEDS}\n")
        f.write(f"- Train Batch Size: {TRAIN_BATCH}\n")
        f.write(f"- Eval Batch Size: {EVAL_BATCH}\n")
        f.write("- Optimizer: Adam (weight_decay=1e-4)\n")
        f.write("- Hedef Metrikler: Loss ve EER (Ikili Kayit Sistemi)\n\n")

        f.write("2. MODEL YAGISI VE KATMAN BILGILERI\n")
        f.write("-" * 40 + "\n")
        f.write("- Orijinal Mimari (Transformer Encoder YOKTUR)\n")
        f.write("- 4x T-ASP (Temporal Attention)\n")
        f.write("- L-ASP (Layer Attention)\n")
        f.write("- OC-Softmax (One-Class Head) r_real=0.9, r_fake=0.5, alpha=20.0\n\n")

        f.write("3. OZNITELIK (FEATURE) CIKARMA\n")
        f.write("-" * 40 + "\n")
        f.write("- Boyut Uyarlama: < 200 frame icin zero-padding, > 200 frame icin HIZALANMIS RASTGELE KIRPMA (Aligned Random Crop)\n\n")

        f.write("="*70 + "\n")
        f.write("                    TEST & ENSEMBLE SONUCLARI (EER %)\n")
        f.write("="*70 + "\n\n")

def run_training():
    print(">>> Orijinal-OC Egitim Asamasi (Phase 1) - Loss ve EER Icin Ayri Kaydedilecek")
    for s in SEEDS:
        folder_name = f"{OUTPUT_BASE}_seed_{s}_B16"
        dir_path = os.path.join(current_dir, folder_name)

        # Eger zaten egitilmis bir best model varsa egitimi atla
        skip_training = False
        if os.path.exists(dir_path):
            existing_pths = [f for f in os.listdir(dir_path) if f.startswith("best_") and f.endswith(".pth")]
            if len(existing_pths) > 0:
                skip_training = True

        if skip_training:
            print(f"\n[Seed {s}] Coktan egitildi, atliyor...")
            continue

        cmd = [sys.executable, "train_rc.py", "--seed", str(s), "--batch_size", str(TRAIN_BATCH), "--output_dir", OUTPUT_BASE]
        print(f"\n[Seed {s}] Egitim Basliyor...")
        subprocess.run(cmd, check=True)

def evaluate_model(model, dataloader, device):
    all_scores, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluated", leave=False):
            f1, f2, f3, f4, labels, _ = batch
            f1, f2, f3, f4 = f1.to(device), f2.to(device), f3.to(device), f4.to(device)
            # transformer/fusion_model inference modunda sadece scores doner
            scores = model(f1, f2, f3, f4)
            all_scores.append(scores.cpu().numpy())
            all_labels.append(labels.numpy())
    return np.concatenate(all_scores), np.concatenate(all_labels)

def get_eer(scores, labels):
    bonafide = scores[labels == 0]
    spoof = scores[labels == 1]
    eer, _ = em.compute_eer(bonafide, spoof)
    return eer * 100

def run_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n>>> Test ve Ensemble Asamasi (Phase 2)")
    models = []

    for seed in SEEDS:
        dir_path = os.path.join(current_dir, f"{OUTPUT_BASE}_seed_{seed}_B16")
        if os.path.exists(dir_path):
            pth_files = [f for f in os.listdir(dir_path) if f.startswith("best_") and f.endswith(".pth")]
            for pth in pth_files:
                p = os.path.join(dir_path, pth)
                m = FusionDeepfakeDetector(input_dim=1024, embedding_dim=256, drop_prob=0.1).to(device)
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

    eval_proto = os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
    test_ds = LADatasetFusionTest(eval_proto, FEATURE_ROOT)
    test_loader = DataLoader(test_ds, batch_size=EVAL_BATCH, shuffle=False)

    model_scores = {}
    ground_truth = None

    print("\n[Tekil Model Testleri]")
    with open(RESULT_FILE, "a", encoding="utf-8") as f:
        f.write("TEKIL MODEL SONUCLARI:\n")
        for name, m in models:
            s, l = evaluate_model(m, test_loader, device)
            if ground_truth is None: ground_truth = l
            model_scores[name] = s
            eer = get_eer(s, l)
            print(f"  {name} | EER: {eer:.4f}%")
            f.write(f"  {name} | EER: {eer:.4f}%\n")

        f.write("\nENSEMBLE KOMBINASYONLARI:\n")
        print("\n[Ensemble Kombinasyonlari]")
        model_names = list(model_scores.keys())
        for combo_size in range(2, len(model_names) + 1):
            for combo in combinations(model_names, combo_size):
                ms = np.zeros_like(ground_truth, dtype=np.float32)
                for name in combo:
                    ms += model_scores[name]
                ms /= combo_size
                eer = get_eer(ms, ground_truth)
                combo_str = " + ".join(combo)
                print(f"  Combo Size {combo_size} | EER: {eer:.4f}% | Models: {combo_str}")
                f.write(f"  Combo Size {combo_size} | Models: [{combo_str}] | EER: {eer:.4f}%\n")

if __name__ == "__main__":
    write_log_header()
    run_training()
    run_test()
