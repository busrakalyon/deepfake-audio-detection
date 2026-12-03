import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import sys
import numpy as np

# Add paths
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, '..', 'eval_metrics'))

from dataset_for import FoRDatasetFusion
from models import get_model
try:
    import eval_metrics as em
except ImportError:
    em = None

def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Protocol path
    protocol_path = os.path.join(current_dir, "protocols", "for_eval.txt")

    dataset = FoRDatasetFusion(protocol_path, args.feature_root, partition="eval", return_filename=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    model = get_model(args.architecture).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()

    all_scores, all_labels, all_filenames = [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Testing {args.architecture} {args.seed}"):
            f1, f2, f3, f4, labels, filenames = batch
            f1, f2, f3, f4, labels = f1.to(device), f2.to(device), f3.to(device), f4.to(device), labels.to(device)

            if args.architecture == "orijinal":
                out = model(f1, f2, f3, f4)
                scores = torch.softmax(out, dim=1)[:, 0] # Prob of bonafide
            else:
                scores = model(f1, f2, f3, f4)

            all_scores.extend(scores.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_filenames.extend(filenames)

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)

    # Save scores
    os.makedirs(args.score_dir, exist_ok=True)
    score_file = os.path.join(args.score_dir, f"{args.architecture}_seed_{args.seed}_scores.txt")
    with open(score_file, 'w') as f:
        for fname, score, label in zip(all_filenames, all_scores, all_labels):
            key = 'bonafide' if label == 0 else 'spoof'
            f.write(f"{fname} {score} {key}\n")

    print(f"Scores saved to {score_file}")

    from sklearn.metrics import roc_curve, accuracy_score, precision_recall_fscore_support

    # Calculate EER
    # Higher score = bonafide (label 0)
    fpr, tpr, thresholds = roc_curve(all_labels, all_scores, pos_label=0)
    fnr = 1 - tpr

    eer_idx = np.nanargmin(np.absolute(fnr - fpr))
    eer = fpr[eer_idx] * 100
    eer_threshold = thresholds[eer_idx]

    print(f"EER: {eer:.4f}%")

    # Calculate Accuracy etc. for reporting using EER threshold
    # Preds: if score >= threshold -> bonafide (0), else spoof (1)
    y_pred = np.where(all_scores >= eer_threshold, 0, 1)

    acc = accuracy_score(all_labels, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(all_labels, y_pred, average='binary', pos_label=1)

    result_path = os.path.join(args.score_dir, "FoR_result.txt")
    with open(result_path, 'a') as rf:
        rf.write(f"\n----------------------------------------\n")
        rf.write(f"FoR DATASET - MODEL: {args.architecture}_seed_{args.seed}\n")
        rf.write(f"  EER:       {eer:.4f}%\n")
        rf.write(f"  Accuracy:  {acc*100:.2f}%\n")
        rf.write(f"  F1-Score:  {f1*100:.2f}%\n")
        rf.write(f"  Precision: {prec*100:.2f}%\n")
        rf.write(f"  Recall:    {rec*100:.2f}%\n")

    return eer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_root", type=str, default=r"data/features/for_original")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--architecture", type=str, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--score_dir", type=str, default="scores_FoR_Orig")
    parser.add_argument("--batch_size", type=int, default=16)
    test(parser.parse_args())
