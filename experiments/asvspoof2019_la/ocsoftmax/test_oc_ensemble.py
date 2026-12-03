import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

# Add paths for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
eval_metrics_dir = os.path.join(current_dir, '..', 'eval_metrics')
sys.path.append(eval_metrics_dir)

from fusion_model import FusionDeepfakeDetector
try:
    import eval_metrics as em
    import evaluate_tDCF_asvspoof19 as tdcf_em
except ImportError:
    em = None
    tdcf_em = None

# Configuration
DATA_ROOT = r"data/raw/asvspoof2019/LA"
FEATURE_ROOT = r"data/features/asvspoof2019_la"
RESULT_FILE = r"results/asvspoof2019_results.txt"

# Model paths
CKPT_27_DIR = r"models/asvspoof2019/ocsoftmax/checkpoints_orijinal_OC_LA_seed_27_B16"
CKPT_666_DIR = r"models/asvspoof2019/ocsoftmax/checkpoints_orijinal_OC_LA_seed_666_B16"

EVAL_BATCH = 256
MAX_LEN = 200

def get_best_eer_path(dir_path):
    files = [f for f in os.listdir(dir_path) if f.startswith("best_model_eer")]
    if not files: return None
    return os.path.join(dir_path, files[0])

class LADatasetFusionTest(Dataset):
    def __init__(self, protocol_path, feature_root, partition="eval", max_len=200):
        self.feature_root, self.partition, self.max_len = feature_root, partition, max_len
        df = pd.read_csv(protocol_path, sep=r'\s+', header=None,
                         names=['speaker_id', 'audio_file_name', 'system_id', '-', 'key'])
        self.files = df['audio_file_name'].values
        self.labels = df['key'].apply(lambda x: 1 if x == 'spoof' else 0).values # 0: bonafide, 1: spoof
        self.keys = df['key'].values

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
            try:
                f = torch.load(p, weights_only=False)['feature']
            except:
                f = torch.zeros((self.max_len, 1024))

            if f.dim() == 3: f = f.squeeze(0)
            if f.shape[0] > self.max_len:
                start = (f.shape[0] - self.max_len) // 2
                f = f[start : start + self.max_len]
            elif f.shape[0] < self.max_len:
                pad_len = self.max_len - f.shape[0]
                f = torch.cat([f, torch.zeros(pad_len, f.shape[1])], dim=0)
            feats.append(f)
        return feats[0], feats[1], feats[2], feats[3], torch.tensor(self.labels[idx]), fname, self.keys[idx]

def run_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Prepare Model 27
    path_27 = get_best_eer_path(CKPT_27_DIR)
    path_666 = get_best_eer_path(CKPT_666_DIR)

    if not path_27 or not path_666:
        print("Error: Could not find best_model_eer files in checkpoints.")
        return

    # Model definition (matches train.py)
    model = FusionDeepfakeDetector(input_dim=1024, embedding_dim=256, drop_prob=0.1).to(device)

    # Protocol path selection
    proto_path = os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
    if not os.path.exists(proto_path):
        proto_path = os.path.join(DATA_ROOT, "ASVspoof2019.LA.cm.eval.trl.txt")

    print(f"Loading dataset from {proto_path}...")
    ds = LADatasetFusionTest(proto_path, FEATURE_ROOT, max_len=MAX_LEN)
    dl = DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False, num_workers=4)

    # --- STEP 1: TEST SEED 27 ---
    print(f"Loading SEED 27 Model from {path_27}...")
    model.load_state_dict(torch.load(path_27, map_location=device, weights_only=False))
    model.eval()

    scores_27 = []
    gt_labels = []
    keys = []

    with torch.no_grad():
        for f1, f2, f3, f4, labels, _, key_batch in tqdm(dl, desc="Seed 27"):
            f1, f2, f3, f4 = f1.to(device), f2.to(device), f3.to(device), f4.to(device)
            sc = model(f1, f2, f3, f4) # OC-Softmax returns score directly (higher=bonafide)
            scores_27.extend(sc.cpu().numpy())
            gt_labels.extend(labels.numpy())
            keys.extend(key_batch)

    scores_27 = np.array(scores_27)
    gt_labels = np.array(gt_labels)
    keys = np.array(keys)

    # --- STEP 2: TEST SEED 666 ---
    print(f"Loading SEED 666 Model from {path_666}...")
    model.load_state_dict(torch.load(path_666, map_location=device, weights_only=False))
    model.eval()

    scores_666 = []
    with torch.no_grad():
        for f1, f2, f3, f4, _, _, _ in tqdm(dl, desc="Seed 666"):
            f1, f2, f3, f4 = f1.to(device), f2.to(device), f3.to(device), f4.to(device)
            sc = model(f1, f2, f3, f4)
            scores_666.extend(sc.cpu().numpy())

    scores_666 = np.array(scores_666)

    # --- CALCULATE METRICS ---
    def compute_metrics(sc, gt, k, label_name):
        eer, eer_thresh = em.compute_eer(sc[k=='bonafide'], sc[k=='spoof'])
        asv_score_file = os.path.join(eval_metrics_dir, "ASVspoof2019.LA.asv.eval.gi.trl.scores.txt")
        _, min_tdcf = tdcf_em.calculate_tDCF_EER(sc[k=='bonafide'], sc[k=='spoof'], asv_score_file)

        preds = (sc <= eer_thresh).astype(int)
        acc = accuracy_score(gt, preds)
        f1 = f1_score(gt, preds)
        rec = recall_score(gt, preds)
        prec = precision_score(gt, preds)

        return {
            "name": label_name,
            "eer": eer * 100,
            "tdcf": min_tdcf,
            "acc": acc * 100,
            "f1": f1,
            "rec": rec,
            "prec": prec
        }

    res_27 = compute_metrics(scores_27, gt_labels, keys, "orijinal_ocsoftmax (Seed 27)")

    # Ensemble: Average scores
    scores_ensemble = (scores_27 + scores_666) / 2.0
    res_ensemble = compute_metrics(scores_ensemble, gt_labels, keys, "orijinal_ocsoftmax Ensemble (Seed 27 + 666)")

    # --- APPEND TO result.txt ---
    with open(RESULT_FILE, "a") as f:
        f.write("\n" + "="*50 + "\n")
        f.write("OC-SOFTMAX ARCHITECTURE RESULTS\n")
        f.write("="*50 + "\n")

        for r in [res_27, res_ensemble]:
            f.write(f"Architecture: {r['name']}\n")
            f.write(f"EER: {r['eer']:.4f}%\n")
            f.write(f"min t-DCF: {r['tdcf']:.4f}\n")
            f.write(f"Accuracy: {r['acc']:.4f}%\n")
            f.write(f"F1 Score: {r['f1']:.4f}\n")
            f.write(f"Recall: {r['rec']:.4f}\n")
            f.write(f"Precision: {r['prec']:.4f}\n")
            f.write("-" * 50 + "\n")

    print(f"Results appended to {RESULT_FILE}")

if __name__ == "__main__":
    run_test()
