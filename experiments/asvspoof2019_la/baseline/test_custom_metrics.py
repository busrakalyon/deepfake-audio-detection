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
    print("Warning: eval_metrics or evaluate_tDCF_asvspoof19 could not be imported.")

# Configuration
DATA_ROOT = r"data/raw/asvspoof2019/LA"
FEATURE_ROOT = r"data/features/asvspoof2019_la"
MODEL_PATH = r"models/asvspoof2019/baseline/best_fusion_model_0.12.pth"
RESULT_FILE = r"results/asvspoof2019_results.txt"
EVAL_BATCH = 256
MAX_LEN = 200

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
            except Exception as e:
                # Fallback to zero features if file is missing (should not happen in ideal case)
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
    print(f"Using device: {device}")

    # 1. Initialize and Load the model
    # Matches original architecture with drop_prob=0.1
    model = FusionDeepfakeDetector(input_dim=1024, num_classes=2, drop_prob=0.1).to(device)

    print(f"Loading model from {MODEL_PATH}...")
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at {MODEL_PATH}")
        return

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)

    state_dict = None
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint: state_dict = checkpoint['model_state_dict']
        elif 'model' in checkpoint: state_dict = checkpoint['model']
        else: state_dict = checkpoint
    else:
        state_dict = checkpoint

    try:
        model.load_state_dict(state_dict)
        print("Model loaded successfully!")
    except RuntimeError:
        model.load_state_dict(state_dict, strict=False)
        print("Model loaded with strict=False (handled potential key mismatches)")

    model.eval()

    # Protocol path selection
    proto_path = os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
    if not os.path.exists(proto_path):
        proto_path = os.path.join(DATA_ROOT, "ASVspoof2019.LA.cm.eval.trl.txt")

    if not os.path.exists(proto_path):
        print(f"Error: Protocol not found: {proto_path}")
        return

    print(f"Loading dataset from {proto_path}...")
    ds = LADatasetFusionTest(proto_path, FEATURE_ROOT, max_len=MAX_LEN)
    dl = DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False, num_workers=4)

    scores = [] # Probability of bonafide
    gt_labels = [] # 0 for bonafide, 1 for spoof
    keys = [] # 'bonafide' or 'spoof' strings

    print("Starting Inference on Eval Set...")
    with torch.no_grad():
        for f1, f2, f3, f4, labels, fnames, key_batch in tqdm(dl):
            f1, f2, f3, f4 = f1.to(device), f2.to(device), f3.to(device), f4.to(device)
            out = model(f1, f2, f3, f4)
            # score is probability of bonafide (class 0) - higher means more likely bonafide
            sc = torch.softmax(out, dim=1)[:, 0]
            scores.extend(sc.cpu().numpy())
            gt_labels.extend(labels.numpy())
            keys.extend(key_batch)

    scores = np.array(scores)
    gt_labels = np.array(gt_labels)
    keys = np.array(keys)

    if em is not None:
        # Calculate EER
        eer, eer_threshold = em.compute_eer(scores[keys=='bonafide'], scores[keys=='spoof'])

        # Calculate min t-DCF
        min_tdcf = 999.0
        if tdcf_em is not None:
            asv_score_file = os.path.join(eval_metrics_dir, "ASVspoof2019.LA.asv.eval.gi.trl.scores.txt")
            _, min_tdcf = tdcf_em.calculate_tDCF_EER(scores[keys=='bonafide'], scores[keys=='spoof'], asv_score_file)

        # Binary decisions based on EER threshold
        # If score > threshold -> bonafide (0), else spoof (1)
        predictions = (scores <= eer_threshold).astype(int)

        # Scikit-learn metrics
        acc = accuracy_score(gt_labels, predictions)
        f1 = f1_score(gt_labels, predictions)
        recall = recall_score(gt_labels, predictions)
        precision = precision_score(gt_labels, predictions)

        # Output to console
        print("\n" + "="*30)
        print("TEST RESULTS")
        print("="*30)
        print(f"Model: {MODEL_PATH}")
        print(f"EER: {eer*100:.4f}%")
        print(f"min t-DCF: {min_tdcf:.4f}")
        print(f"Accuracy: {acc*100:.4f}%")
        print(f"F1 Score: {f1:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"Precision: {precision:.4f}")
        print("="*30)

        # Write to result.txt
        with open(RESULT_FILE, "w") as f:
            f.write(f"Test Results for Model: {MODEL_PATH}\n")
            f.write(f"Protocol: {proto_path}\n")
            f.write("-" * 50 + "\n")
            f.write(f"EER: {eer*100:.4f}%\n")
            f.write(f"min t-DCF: {min_tdcf:.4f}\n")
            f.write(f"Accuracy: {acc*100:.4f}%\n")
            f.write(f"F1 Score: {f1:.4f}\n")
            f.write(f"Recall: {recall:.4f}\n")
            f.write(f"Precision: {precision:.4f}\n")
            f.write("-" * 50 + "\n")
            f.write(f"Threshold (EER): {eer_threshold:.6f}\n")

        print(f"\nResults saved to {RESULT_FILE}")
    else:
        print("eval_metrics logic not found. Could not compute results.")

if __name__ == "__main__":
    run_test()
