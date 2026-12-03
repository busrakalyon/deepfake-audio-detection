import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

# Configuration
DATA_ROOT = r"data/raw/asvspoof2019/LA"
FEATURE_ROOT = r"data/features/asvspoof2019_la"
RESULT_FILE = r"results/asvspoof2019_results.txt"
EVAL_BATCH = 64 # Larger models, lower batch to be safe on VRAM
MAX_LEN = 200

# Metric paths
EVAL_METRICS_DIR = r"experiments/asvspoof2019_la/eval_metrics"
sys.path.append(EVAL_METRICS_DIR)
import eval_metrics as em
import evaluate_tDCF_asvspoof19 as tdcf_em

# Import architectures
sys.path.append(r"experiments/asvspoof2019_la/conformer")
import fusion_model as conformer_model

sys.path.append(r"experiments/asvspoof2019_la/transformer")
# We need to be careful with imports since both have fusion_model.py
# We will reload or import with different names if possible, but simpler is to use absolute paths in a function
def get_conformer_model():
    from fusion_model import FusionDeepfakeDetector
    return FusionDeepfakeDetector(input_dim=1024, embedding_dim=256, drop_prob=0.1)

# Helper to find best eer model
def get_best_eer_path(dir_path):
    files = [f for f in os.listdir(dir_path) if f.startswith("best_model_eer")]
    if not files: return None
    return os.path.join(dir_path, files[0])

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
            try: f = torch.load(p, weights_only=False)['feature']
            except: f = torch.zeros((self.max_len, 1024))
            if f.dim() == 3: f = f.squeeze(0)
            if f.shape[0] > self.max_len: f = f[:self.max_len] # Start Crop as requested
            elif f.shape[0] < self.max_len: f = torch.cat([f, torch.zeros(self.max_len - f.shape[0], f.shape[1])], dim=0)
            feats.append(f)
        return feats[0], feats[1], feats[2], feats[3], torch.tensor(self.labels[idx]), fname, self.keys[idx]

def compute_metrics(sc, gt, k, label_name):
    eer, eer_thresh = em.compute_eer(sc[k=='bonafide'], sc[k=='spoof'])
    asv_score_file = os.path.join(EVAL_METRICS_DIR, "ASVspoof2019.LA.asv.eval.gi.trl.scores.txt")
    _, min_tdcf = tdcf_em.calculate_tDCF_EER(sc[k=='bonafide'], sc[k=='spoof'], asv_score_file)
    preds = (sc <= eer_thresh).astype(int)
    acc = accuracy_score(gt, preds)
    f1 = f1_score(gt, preds)
    rec = recall_score(gt, preds)
    prec = precision_score(gt, preds)
    return {
        "name": label_name, "eer": eer * 100, "tdcf": min_tdcf,
        "acc": acc * 100, "f1": f1 * 100, "rec": rec * 100, "prec": prec * 100
    }

def run_conformer_tests(dl, device, gt_labels, keys):
    print("\n--- CONFORMER TESTS ---")
    sys.path.insert(0, r"experiments/asvspoof2019_la/conformer")
    import fusion_model as cf_mod
    import importlib
    importlib.reload(cf_mod)

    model = cf_mod.FusionDeepfakeDetector(input_dim=1024, embedding_dim=256, drop_prob=0.1).to(device)

    path_7777 = get_best_eer_path(r"models/asvspoof2019/conformer/checkpoints_conformer_OC_LA_seed_7777_B16")
    path_666 = get_best_eer_path(r"models/asvspoof2019/conformer/checkpoints_conformer_OC_LA_seed_666_B16")

    def get_scores(path):
        model.load_state_dict(torch.load(path, map_location=device, weights_only=False))
        model.eval()
        scores = []
        with torch.no_grad():
            for f1, f2, f3, f4, _, _, _ in tqdm(dl, desc=f"Inference {os.path.basename(path)}"):
                f1, f2, f3, f4 = f1.to(device), f2.to(device), f3.to(device), f4.to(device)
                sc = model(f1, f2, f3, f4)
                scores.extend(sc.cpu().numpy())
        return np.array(scores)

    sc_7777 = get_scores(path_7777)
    sc_666 = get_scores(path_666)
    sc_ens = (sc_7777 + sc_666) / 2.0

    res_7777 = compute_metrics(sc_7777, gt_labels, keys, "Conformer (Seed 7777)")
    res_ens = compute_metrics(sc_ens, gt_labels, keys, "Conformer Ensemble (Seed 7777 + 666)")

    # Cleanup for next architecture
    sys.path.remove(r"experiments/asvspoof2019_la/conformer")
    return res_7777, res_ens

def run_transformer_tests(dl, device, gt_labels, keys):
    print("\n--- TRANSFORMER TESTS ---")
    sys.path.insert(0, r"experiments/asvspoof2019_la/transformer")
    import fusion_model as tr_mod
    import importlib
    importlib.reload(tr_mod)

    model = tr_mod.FusionDeepfakeDetector(input_dim=1024, embedding_dim=256, drop_prob=0.1).to(device)

    path_13 = get_best_eer_path(r"models/asvspoof2019/transformer/checkpoints_trans_OC_LA_seed_13_B16")
    path_666 = get_best_eer_path(r"models/asvspoof2019/transformer/checkpoints_trans_OC_LA_seed_666_B16")

    def get_scores(path):
        model.load_state_dict(torch.load(path, map_location=device, weights_only=False))
        model.eval()
        scores = []
        with torch.no_grad():
            for f1, f2, f3, f4, _, _, _ in tqdm(dl, desc=f"Inference {os.path.basename(path)}"):
                f1, f2, f3, f4 = f1.to(device), f2.to(device), f3.to(device), f4.to(device)
                sc = model(f1, f2, f3, f4)
                scores.extend(sc.cpu().numpy())
        return np.array(scores)

    sc_13 = get_scores(path_13)
    sc_666 = get_scores(path_666)
    sc_ens = (sc_13 + sc_666) / 2.0

    res_13 = compute_metrics(sc_13, gt_labels, keys, "Transformer (Seed 13)")
    res_ens = compute_metrics(sc_ens, gt_labels, keys, "Transformer Ensemble (Seed 13 + 666)")

    sys.path.remove(r"experiments/asvspoof2019_la/transformer")
    return res_13, res_ens

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proto_path = os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
    if not os.path.exists(proto_path): proto_path = os.path.join(DATA_ROOT, "ASVspoof2019.LA.cm.eval.trl.txt")

    ds = LADatasetFusionTest(proto_path, FEATURE_ROOT, max_len=MAX_LEN)
    dl = DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False, num_workers=4)

    # Get ground truth once
    gt_labels = ds.labels
    keys = ds.keys

    c_res1, c_res2 = run_conformer_tests(dl, device, gt_labels, keys)
    t_res1, t_res2 = run_transformer_tests(dl, device, gt_labels, keys)

    with open(RESULT_FILE, "a") as f:
        # CONFORMER
        f.write("\n" + "="*50 + "\n")
        f.write("CONFORMER ARCHITECTURE RESULTS\n")
        f.write("="*50 + "\n")
        for r in [c_res1, c_res2]:
            f.write(f"Architecture: {r['name']}\n")
            f.write(f"EER: {r['eer']:.4f}%\n")
            f.write(f"min t-DCF: {r['tdcf']:.4f}\n")
            f.write(f"Accuracy: {r['acc']:.2f}%\n")
            f.write(f"F1 Score: {r['f1']:.2f}\n")
            f.write(f"Recall: {r['rec']:.2f}\n")
            f.write(f"Precision: {r['prec']:.2f}\n")
            f.write("-" * 50 + "\n")

        # TRANSFORMER
        f.write("\n" + "="*50 + "\n")
        f.write("TRANSFORMER ARCHITECTURE RESULTS\n")
        f.write("="*50 + "\n")
        for r in [t_res1, t_res2]:
            f.write(f"Architecture: {r['name']}\n")
            f.write(f"EER: {r['eer']:.4f}%\n")
            f.write(f"min t-DCF: {r['tdcf']:.4f}\n")
            f.write(f"Accuracy: {r['acc']:.2f}%\n")
            f.write(f"F1 Score: {r['f1']:.2f}\n")
            f.write(f"Recall: {r['rec']:.2f}\n")
            f.write(f"Precision: {r['prec']:.2f}\n")
            f.write("-" * 50 + "\n")

    print(f"All records appended to {RESULT_FILE}")

if __name__ == "__main__":
    main()
