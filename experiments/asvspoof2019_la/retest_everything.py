import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
import importlib.util

# Configuration
DATA_ROOT = r"data/raw/asvspoof2019/LA"
FEATURE_ROOT = r"data/features/asvspoof2019_la"
RESULT_FILE = r"results/asvspoof2019_results.txt"
EVAL_BATCH = 64
MAX_LEN = 200
EVAL_METRICS_DIR = r"experiments/asvspoof2019_la/eval_metrics"
sys.path.append(EVAL_METRICS_DIR)
import eval_metrics as em
import evaluate_tDCF_asvspoof19 as tdcf_em

# Proto path
PROTO_PATH = os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
if not os.path.exists(PROTO_PATH): PROTO_PATH = os.path.join(DATA_ROOT, "ASVspoof2019.LA.cm.eval.trl.txt")

def load_model_from_path(module_path, checkpoint_path, device, model_type="oc"):
    spec = importlib.util.spec_from_file_location("fusion_model", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if model_type == "standard":
        model = module.FusionDeepfakeDetector(input_dim=1024, num_classes=2, drop_prob=0.1)
    else:
        model = module.FusionDeepfakeDetector(input_dim=1024, embedding_dim=256, drop_prob=0.1)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False))
    model.to(device)
    model.eval()
    return model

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
            if f.shape[0] > self.max_len: f = f[:self.max_len]
            elif f.shape[0] < self.max_len: f = torch.cat([f, torch.zeros(self.max_len - f.shape[0], f.shape[1])], dim=0)
            feats.append(f)
        return feats[0], feats[1], feats[2], feats[3]

def compute_metrics(sc, gt, k, label_name):
    eer, eer_thresh = em.compute_eer(sc[k=='bonafide'], sc[k=='spoof'])
    asv_score_file = os.path.join(EVAL_METRICS_DIR, "ASVspoof2019.LA.asv.eval.gi.trl.scores.txt")
    _, min_tdcf = tdcf_em.calculate_tDCF_EER(sc[k=='bonafide'], sc[k=='spoof'], asv_score_file)
    preds = (sc <= eer_thresh).astype(int)
    return {
        "name": label_name, "eer": eer * 100, "tdcf": min_tdcf,
        "acc": accuracy_score(gt, preds) * 100, "f1": f1_score(gt, preds) * 100,
        "rec": recall_score(gt, preds) * 100, "prec": precision_score(gt, preds) * 100
    }

def get_scores(model, dl, device, desc):
    scores = []
    with torch.no_grad():
        for f1, f2, f3, f4 in tqdm(dl, desc=desc):
            f1, f2, f3, f4 = f1.to(device), f2.to(device), f3.to(device), f4.to(device)
            out = model(f1, f2, f3, f4)
            if out.dim() == 2 and out.shape[1] == 2:
                sc = torch.softmax(out, dim=1)[:, 0]
            else:
                sc = out.flatten()
            scores.append(sc.cpu().numpy())
    return np.concatenate(scores)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = LADatasetFusionTest(PROTO_PATH, FEATURE_ROOT)
    dl = DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False, num_workers=0)
    gt, keys = ds.labels, ds.keys

    # Storage for results
    results = {}

    # --- 1. Original 0.12 ---
    print("\n[1/4] Testing Original 0.12 Model...")
    m = load_model_from_path(r"experiments/asvspoof2019_la/baseline/fusion_model.py", r"models/asvspoof2019/baseline/best_fusion_model_0.12.pth", device, "standard")
    sc_012 = get_scores(m, dl, device, "0.12-Model")
    results['0.12'] = compute_metrics(sc_012, gt, keys, "best_fusion_model_0.12.pth")

    # --- 2. OC-Softmax ---
    print("\n[2/4] Testing OC-Softmax Standards...")
    oc_path = r"experiments/asvspoof2019_la/ocsoftmax/fusion_model.py"
    cp_27_loss = r"models/asvspoof2019/ocsoftmax/checkpoints_orijinal_OC_LA_seed_27_B16/best_model_loss_epoch13.pth"
    cp_27_eer = r"models/asvspoof2019/ocsoftmax/checkpoints_orijinal_OC_LA_seed_27_B16/best_model_eer_epoch12.pth"
    cp_666_eer = r"models/asvspoof2019/ocsoftmax/checkpoints_orijinal_OC_LA_seed_666_B16/best_model_eer_epoch14.pth"

    m = load_model_from_path(oc_path, cp_27_loss, device, "oc")
    sc_27_loss = get_scores(m, dl, device, "OC-27-Loss")
    m = load_model_from_path(oc_path, cp_27_eer, device, "oc")
    sc_27_eer = get_scores(m, dl, device, "OC-27-EER")
    m = load_model_from_path(oc_path, cp_666_eer, device, "oc")
    sc_666_eer = get_scores(m, dl, device, "OC-666-EER")

    results['oc_27_loss'] = compute_metrics(sc_27_loss, gt, keys, "Seed 27 (best_model_loss_epoch13)")
    results['oc_27_eer'] = compute_metrics(sc_27_eer, gt, keys, "Seed 27 (best_model_eer_epoch12)")
    results['oc_ensemble'] = compute_metrics((sc_27_eer + sc_666_eer)/2.0, gt, keys, "OC Ensemble (Seed 666 EER + Seed 27 EER)")

    # --- 3. Transformer ---
    print("\n[3/4] Testing Transformer Architecture...")
    tr_path = r"experiments/asvspoof2019_la/transformer/fusion_model.py"
    cp_13_loss = r"models/asvspoof2019/transformer/checkpoints_trans_OC_LA_seed_13_B16/best_model_loss_epoch14.pth"
    cp_13_eer = r"models/asvspoof2019/transformer/checkpoints_trans_OC_LA_seed_13_B16/best_model_eer_epoch5.pth"
    cp_666_loss = r"models/asvspoof2019/transformer/checkpoints_trans_OC_LA_seed_666_B16/best_model_loss_epoch8.pth"

    m = load_model_from_path(tr_path, cp_13_loss, device, "oc")
    sc_13_loss = get_scores(m, dl, device, "Trans-13-Loss")
    m = load_model_from_path(tr_path, cp_13_eer, device, "oc")
    sc_13_eer = get_scores(m, dl, device, "Trans-13-EER")
    m = load_model_from_path(tr_path, cp_666_loss, device, "oc")
    sc_666_loss = get_scores(m, dl, device, "Trans-666-Loss")

    results['tr_13_loss'] = compute_metrics(sc_13_loss, gt, keys, "Seed 13 (best_model_loss_epoch14)")
    results['tr_13_eer'] = compute_metrics(sc_13_eer, gt, keys, "Seed 13 (best_model_eer_epoch5)")
    results['tr_ensemble'] = compute_metrics((sc_13_loss + sc_666_loss)/2.0, gt, keys, "Trans Ensemble (Seed 666 Loss + Seed 13 Loss)")

    # --- 4. Conformer ---
    print("\n[4/4] Testing Conformer Architecture...")
    cf_path = r"experiments/asvspoof2019_la/conformer/fusion_model.py"
    cp_7777_eer = r"models/asvspoof2019/conformer/checkpoints_conformer_OC_LA_seed_7777_B16/best_model_eer_epoch5.pth"
    cp_666_loss = r"models/asvspoof2019/conformer/checkpoints_conformer_OC_LA_seed_666_B16/best_model_loss_epoch13.pth"
    cp_666_eer = r"models/asvspoof2019/conformer/checkpoints_conformer_OC_LA_seed_666_B16/best_model_eer_epoch13.pth"

    m = load_model_from_path(cf_path, cp_7777_eer, device, "oc")
    sc_7777_eer = get_scores(m, dl, device, "Conf-7777-EER")
    m = load_model_from_path(cf_path, cp_666_loss, device, "oc")
    sc_666_loss = get_scores(m, dl, device, "Conf-666-Loss")
    m = load_model_from_path(cf_path, cp_666_eer, device, "oc")
    sc_666_eer = get_scores(m, dl, device, "Conf-666-EER")

    results['cf_7777_eer'] = compute_metrics(sc_7777_eer, gt, keys, "Seed 7777 (best_model_eer_epoch5)")
    results['cf_666_loss'] = compute_metrics(sc_666_loss, gt, keys, "Seed 666 (best_model_loss_epoch13)")
    results['cf_ensemble'] = compute_metrics((sc_666_eer + sc_7777_eer)/2.0, gt, keys, "Conf Ensemble (Seed 666 EER + Seed 7777 EER)")

    # --- WRITE ALL TO FILE ---
    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        # Part 1: Original
        r = results['0.12']
        f.write(f"Test Results for Model: {r['name']}\n")
        f.write(f"Protocol: {PROTO_PATH}\n")
        f.write("-" * 50 + "\n")
        f.write(f"EER: {r['eer']:.4f}%\n")
        f.write(f"min t-DCF: {r['tdcf']:.4f}\n")
        f.write(f"Accuracy: {r['acc']:.2f}%\n")
        f.write(f"F1 Score: {r['f1']:.2f}\n")
        f.write(f"Recall: {r['rec']:.2f}\n")
        f.write(f"Precision: {r['prec']:.2f}\n")
        f.write("-" * 50 + "\n\n")

        # Part 2: OC-Softmax
        f.write("=" * 50 + "\n")
        f.write("OC-SOFTMAX ARCHITECTURE RESULTS\n")
        f.write("=" * 50 + "\n")
        for k in ['oc_27_loss', 'oc_27_eer', 'oc_ensemble']:
            r = results[k]
            f.write(f"Architecture: {r['name']}\n")
            f.write(f"EER: {r['eer']:.4f}%\n")
            f.write(f"min t-DCF: {r['tdcf']:.4f}\n")
            f.write(f"Accuracy: {r['acc']:.2f}%\n")
            f.write(f"F1 Score: {r['f1']:.2f}\n")
            f.write(f"Recall: {r['rec']:.2f}\n")
            f.write(f"Precision: {r['prec']:.2f}\n")
            f.write("-" * 50 + "\n")
        f.write("\n")

        # Part 3: Transformer
        f.write("=" * 50 + "\n")
        f.write("TRANSFORMER ARCHITECTURE RESULTS\n")
        f.write("=" * 50 + "\n")
        for k in ['tr_13_loss', 'tr_13_eer', 'tr_ensemble']:
            r = results[k]
            f.write(f"Architecture: {r['name']}\n")
            f.write(f"EER: {r['eer']:.4f}%\n")
            f.write(f"min t-DCF: {r['tdcf']:.4f}\n")
            f.write(f"Accuracy: {r['acc']:.2f}%\n")
            f.write(f"F1 Score: {r['f1']:.2f}\n")
            f.write(f"Recall: {r['rec']:.2f}\n")
            f.write(f"Precision: {r['prec']:.2f}\n")
            f.write("-" * 50 + "\n")
        f.write("\n")

        # Part 4: Conformer
        f.write("=" * 50 + "\n")
        f.write("CONFORMER ARCHITECTURE RESULTS\n")
        f.write("=" * 50 + "\n")
        for k in ['cf_7777_eer', 'cf_666_loss', 'cf_ensemble']:
            r = results[k]
            f.write(f"Architecture: {r['name']}\n")
            f.write(f"EER: {r['eer']:.4f}%\n")
            f.write(f"min t-DCF: {r['tdcf']:.4f}\n")
            f.write(f"Accuracy: {r['acc']:.2f}%\n")
            f.write(f"F1 Score: {r['f1']:.2f}\n")
            f.write(f"Recall: {r['rec']:.2f}\n")
            f.write(f"Precision: {r['prec']:.2f}\n")
            f.write("-" * 50 + "\n")
        f.write("\n")

    print(f"\nDone! All results written to {RESULT_FILE}")

if __name__ == "__main__":
    main()
