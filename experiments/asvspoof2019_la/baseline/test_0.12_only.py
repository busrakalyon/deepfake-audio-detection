import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, '..', 'eval_metrics'))

from fusion_model import FusionDeepfakeDetector
try:
    import eval_metrics as em
except ImportError:
    em = None

# Cfg
DATA_ROOT = r"data/raw/asvspoof2019/LA"
FEATURE_ROOT = r"data/features/asvspoof2019_la"
MODEL_PATH = r"models/asvspoof2019/baseline/best_fusion_model_0.12.pth"
EVAL_BATCH = 256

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

    # 1. Load the model
    # We use drop_prob=0.1 which is common in newer sessions
    model = FusionDeepfakeDetector(input_dim=1024, num_classes=2, drop_prob=0.1).to(device)

    print(f"Loading model from {MODEL_PATH}...")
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
    except RuntimeError as e:
        print(f"Direct load failed, trying non-strict... Error: {e}")
        try:
            model.load_state_dict(state_dict, strict=False)
            print("Model loaded with strict=False (Missing keys or unexpected keys might exist)")
        except:
            print("Total failure loading model.")
            return

    model.eval()

    proto_path = os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
    if not os.path.exists(proto_path):
        proto_path = os.path.join(DATA_ROOT, "ASVspoof2019.LA.cm.eval.trl.txt")

    print(f"Loading dataset from {proto_path}...")
    ds = LADatasetFusionTest(proto_path, FEATURE_ROOT)
    dl = DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False, num_workers=4)

    scores = []
    keys = []

    print("Starting Inference on Eval Set...")
    with torch.no_grad():
        for f1, f2, f3, f4, _, fnames, key_batch in tqdm(dl):
            f1, f2, f3, f4 = f1.to(device), f2.to(device), f3.to(device), f4.to(device)
            out = model(f1, f2, f3, f4)
            # score is probability of bonafide (class 0)
            sc = torch.softmax(out, dim=1)[:, 0]
            scores.extend(sc.cpu().numpy())
            keys.extend(key_batch)

    scores = np.array(scores)
    keys = np.array(keys)

    if em is not None:
        eer, _ = em.compute_eer(scores[keys=='bonafide'], scores[keys=='spoof'])
        print(f"\n>>> FINAL EER for 0.12 Model: {eer*100:.4f}%")

        # Save results to a file
        with open("test_0.12_results.txt", "w") as f:
            f.write(f"Model Path: {MODEL_PATH}\n")
            f.write(f"EER Result: {eer*100:.4f}%\n")
    else:
        print("eval_metrics wrapper not found. Could not compute EER.")

if __name__ == "__main__":
    run_test()
