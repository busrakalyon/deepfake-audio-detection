"""
ASVspoof 2019 LA - Skor Dosyası Oluşturma
==========================================
Önceden çıkarılmış özelliklerle tüm modellerin skorlarını kaydeder.
2021 LA testiyle aynı model ağırlıkları ve aynı skor hesaplama (LLR) kullanılır.
"""
import os, sys, importlib.util
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

# ========================== PATHS ==========================
DATA_ROOT    = r"data/raw/asvspoof2019/LA"
FEATURE_ROOT = r"data/features/asvspoof2019_la"
RESULT_FILE  = r"results/asvspoof2019_results.txt"
SCORE_DIR    = r"outputs/scores/asvspoof2019"
os.makedirs(SCORE_DIR, exist_ok=True)

EVAL_METRICS_DIR = r"experiments/asvspoof2019_la/eval_metrics"
sys.path.append(EVAL_METRICS_DIR)
import eval_metrics as em
import evaluate_tDCF_asvspoof19 as tdcf_em

EVAL_BATCH = 64
MAX_LEN    = 200

PROTO_PATH = os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
if not os.path.exists(PROTO_PATH):
    PROTO_PATH = os.path.join(DATA_ROOT, "ASVspoof2019.LA.cm.eval.trl.txt")

# ========================== MODEL CONFIGS ==========================
PROJECT = r"."
MODELS = [
    ("Orig_012",
     r"experiments/asvspoof2019_la/baseline/fusion_model.py",
     r"models/asvspoof2019/baseline/best_fusion_model_0.12.pth",
     "standard"),
    ("OC_27_Loss",
     r"experiments/asvspoof2019_la/ocsoftmax/fusion_model.py",
     r"models/asvspoof2019/ocsoftmax/checkpoints_orijinal_OC_LA_seed_27_B16/best_model_loss_epoch13.pth",
     "oc"),
    ("OC_27_EER",
     r"experiments/asvspoof2019_la/ocsoftmax/fusion_model.py",
     r"models/asvspoof2019/ocsoftmax/checkpoints_orijinal_OC_LA_seed_27_B16/best_model_eer_epoch12.pth",
     "oc"),
    ("OC_666_EER",
     r"experiments/asvspoof2019_la/ocsoftmax/fusion_model.py",
     r"models/asvspoof2019/ocsoftmax/checkpoints_orijinal_OC_LA_seed_666_B16/best_model_eer_epoch14.pth",
     "oc"),
    ("Trans_13_Loss",
     r"experiments/asvspoof2019_la/transformer/fusion_model.py",
     r"models/asvspoof2019/transformer/checkpoints_trans_OC_LA_seed_13_B16/best_model_loss_epoch14.pth",
     "oc"),
    ("Trans_13_EER",
     r"experiments/asvspoof2019_la/transformer/fusion_model.py",
     r"models/asvspoof2019/transformer/checkpoints_trans_OC_LA_seed_13_B16/best_model_eer_epoch5.pth",
     "oc"),
    ("Trans_666_Loss",
     r"experiments/asvspoof2019_la/transformer/fusion_model.py",
     r"models/asvspoof2019/transformer/checkpoints_trans_OC_LA_seed_666_B16/best_model_loss_epoch8.pth",
     "oc"),
    ("Conf_7777_EER",
     r"experiments/asvspoof2019_la/conformer/fusion_model.py",
     r"models/asvspoof2019/conformer/checkpoints_conformer_OC_LA_seed_7777_B16/best_model_eer_epoch5.pth",
     "oc"),
    ("Conf_666_Loss",
     r"experiments/asvspoof2019_la/conformer/fusion_model.py",
     r"models/asvspoof2019/conformer/checkpoints_conformer_OC_LA_seed_666_B16/best_model_loss_epoch13.pth",
     "oc"),
    ("Conf_666_EER",
     r"experiments/asvspoof2019_la/conformer/fusion_model.py",
     r"models/asvspoof2019/conformer/checkpoints_conformer_OC_LA_seed_666_B16/best_model_eer_epoch13.pth",
     "oc"),
]

ENSEMBLES = [
    ("OC_Ensemble (666_EER + 27_EER)",      ["OC_666_EER",    "OC_27_EER"]),
    ("Trans_Ensemble (666_Loss + 13_Loss)",  ["Trans_666_Loss", "Trans_13_Loss"]),
    ("Conf_Ensemble (666_EER + 7777_EER)",   ["Conf_666_EER",  "Conf_7777_EER"]),
]

# ========================== DATASET ==========================
class LADatasetFusionTest(Dataset):
    def __init__(self, protocol_path, feature_root, partition="eval", max_len=200):
        self.feature_root, self.partition, self.max_len = feature_root, partition, max_len
        df = pd.read_csv(protocol_path, sep=r'\s+', header=None,
                         names=['speaker_id', 'audio_file_name', 'system_id', '-', 'key'])
        self.files  = df['audio_file_name'].values
        self.labels = df['key'].apply(lambda x: 1 if x == 'spoof' else 0).values
        self.keys   = df['key'].values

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
            if not os.path.exists(p):
                p = p.replace(".pt", ".flac.pt")
            f = torch.load(p, weights_only=False)['feature']
            if f.dim() == 3: f = f.squeeze(0)
            if f.shape[0] > self.max_len: f = f[:self.max_len]
            elif f.shape[0] < self.max_len:
                f = torch.cat([f, torch.zeros(self.max_len - f.shape[0], f.shape[1])], dim=0)
            feats.append(f)
        return feats[0], feats[1], feats[2], feats[3], fname

# ========================== HELPERS ==========================
def load_fusion_model(module_path, cp_path, device, mtype):
    spec = importlib.util.spec_from_file_location("fusion_model", module_path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mtype == "standard":
        m = mod.FusionDeepfakeDetector(input_dim=1024, num_classes=2, drop_prob=0.1)
    else:
        m = mod.FusionDeepfakeDetector(input_dim=1024, embedding_dim=256, drop_prob=0.1)
    ckpt = torch.load(cp_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        m.load_state_dict(ckpt['model_state_dict'])
    else:
        m.load_state_dict(ckpt)
    return m.to(device).eval()

def save_scores(fnames, scores, path):
    with open(path, "w") as f:
        for fn, s in zip(fnames, scores):
            f.write(f"{fn} {s:.6f}\n")

# ========================== MAIN ==========================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ds = LADatasetFusionTest(PROTO_PATH, FEATURE_ROOT)
    dl = DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False, num_workers=0)

    gt   = ds.labels
    keys = ds.keys
    asv_score_file = os.path.join(EVAL_METRICS_DIR, "ASVspoof2019.LA.asv.eval.gi.trl.scores.txt")

    # Load all models
    print(f"Loading {len(MODELS)} fusion models...")
    loaded = [(cfg[0], load_fusion_model(cfg[1], cfg[2], device, cfg[3]), cfg[3])
              for cfg in MODELS]

    # Collect scores
    scores = {cfg[0]: [] for cfg in MODELS}
    fnames_all = []

    with torch.no_grad():
        for f1, f2, f3, f4, fnames in tqdm(dl, desc="2019 LA Inference"):
            f1, f2, f3, f4 = f1.to(device), f2.to(device), f3.to(device), f4.to(device)
            for name, model, mtype in loaded:
                out = model(f1, f2, f3, f4)
                if mtype == "standard":
                    sc = out[:, 0] - out[:, 1]  # LLR (2021 ile aynı)
                else:
                    sc = out.flatten()
                scores[name].extend(sc.cpu().numpy().tolist())
            fnames_all.extend(fnames)

    # REPORTING
    print("Computing metrics and saving scores...")
    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        f.write("ASVSPOOF 2019 LA - COMPREHENSIVE TEST RESULTS\n")
        f.write("=" * 60 + "\n\n")

        def report(name, sc_list):
            sc = np.array(sc_list)
            bona, spoof = sc[keys=='bonafide'], sc[keys=='spoof']
            eer, thresh = em.compute_eer(bona, spoof)
            _, min_tdcf = tdcf_em.calculate_tDCF_EER(bona, spoof, asv_score_file)
            preds = (sc <= thresh).astype(int)
            f.write(f"MODEL: {name}\n")
            f.write(f"  EER:       {eer*100:.4f}%\n")
            f.write(f"  min t-DCF: {min_tdcf:.4f}\n")
            f.write(f"  Accuracy:  {accuracy_score(gt, preds)*100:.2f}%\n")
            f.write(f"  F1-Score:  {f1_score(gt, preds)*100:.2f}%\n")
            f.write(f"  Precision: {precision_score(gt, preds)*100:.2f}%\n")
            f.write(f"  Recall:    {recall_score(gt, preds)*100:.2f}%\n")
            f.write("-" * 40 + "\n")
            # Save score file
            safe = name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")
            save_scores(fnames_all, sc, os.path.join(SCORE_DIR, f"scores_{safe}.txt"))

        f.write("TEKIL MODEL SONUCLARI\n" + "-" * 40 + "\n")
        for name, _, _ in loaded:
            report(name, scores[name])

        f.write("\nENSEMBLE SONUCLARI\n" + "=" * 40 + "\n")
        for ens_name, members in ENSEMBLES:
            avg = np.mean([np.array(scores[m]) for m in members], axis=0)
            report(ens_name, avg)

    print(f"\nTamamlandi!")
    print(f"Sonuclar: {RESULT_FILE}")
    print(f"Skor dosyalari: {SCORE_DIR}")

if __name__ == "__main__":
    main()
