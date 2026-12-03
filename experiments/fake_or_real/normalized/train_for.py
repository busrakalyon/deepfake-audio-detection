import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import sys
import random
import numpy as np
import torch.nn.functional as F

# Add eval_metrics to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, '..', 'eval_metrics'))

from dataset_for import FoRDatasetFusion
from models import get_model
try:
    import eval_metrics as em
except ImportError:
    em = None

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def validate_metrics(model, architecture, loader, device):
    model.eval()
    all_scores, all_labels = [], []
    total_loss = 0
    with torch.no_grad():
        for batch in loader:
            f1, f2, f3, f4, labels = batch
            f1, f2, f3, f4, labels = f1.to(device), f2.to(device), f3.to(device), f4.to(device), labels.to(device)

            if architecture == "orijinal":
                loss, out = model(f1, f2, f3, f4, labels=labels)
                scores = torch.softmax(out, dim=1)[:, 0]  # Prob of bonafide
            else:
                loss, scores = model(f1, f2, f3, f4, labels=labels)

            total_loss += loss.item()
            all_scores.extend(scores.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    all_scores, all_labels = np.array(all_scores), np.array(all_labels)

    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(all_labels, all_scores, pos_label=0)
    fnr = 1 - tpr
    eer = fpr[np.nanargmin(np.absolute(fnr - fpr))] * 100

    return avg_loss, eer

def train(args):
    set_seed(args.seed)
    args.output_dir = os.path.join(args.output_dir, f"{args.architecture}_seed_{args.seed}")

    # Skip if already trained
    if os.path.exists(os.path.join(args.output_dir, "best_model_eer.pth")):
        print(f"Model {args.architecture} seed {args.seed} already trained. Skipping.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    protocol_dir = os.path.join(current_dir, "protocols")
    train_proto = os.path.join(protocol_dir, "for_train.txt")
    dev_proto = os.path.join(protocol_dir, "for_dev.txt")

    train_ds = FoRDatasetFusion(train_proto, args.feature_root, partition="train")
    dev_ds = FoRDatasetFusion(dev_proto, args.feature_root, partition="dev")
    tl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    dl = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False)

    model = get_model(args.architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(tl))

    best_val_loss = float('inf')
    best_val_eer = float('inf')
    pc = 0

    last_loss_path = None
    last_eer_path = None

    for epoch in range(args.epochs):
        model.train()
        r_loss = 0
        pb = tqdm(tl, desc=f"Epoch {epoch+1} {args.architecture} Seed {args.seed}")
        for batch in pb:
            f1, f2, f3, f4, labels = batch
            f1, f2, f3, f4, labels = f1.to(device), f2.to(device), f3.to(device), f4.to(device), labels.to(device)
            optimizer.zero_grad()

            if args.architecture == "orijinal":
                loss, out = model(f1, f2, f3, f4, labels=labels)
            else:
                loss, scores = model(f1, f2, f3, f4, labels=labels)

            loss.backward()
            optimizer.step()
            scheduler.step()
            r_loss += loss.item()
            pb.set_postfix(train_loss=r_loss/(pb.n+1))

        v_loss, v_eer = validate_metrics(model, args.architecture, dl, device)
        print(f"Epoch {epoch+1} Val Loss: {v_loss:.4f} | Val EER: {v_eer:.4f}%")

        improved = False

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            loss_model_name = f"best_model_loss_epoch{epoch+1}.pth"
            current_loss_path = os.path.join(args.output_dir, loss_model_name)
            torch.save(model.state_dict(), current_loss_path)
            if last_loss_path and os.path.exists(last_loss_path) and last_loss_path != current_loss_path:
                try: os.remove(last_loss_path)
                except: pass
            last_loss_path = current_loss_path
            print(f"--> Saved! New Best Dev Loss: {best_val_loss:.4f} -> {loss_model_name}")
            improved = True

        if v_eer < best_val_eer:
            best_val_eer = v_eer
            eer_model_name = f"best_model_eer_epoch{epoch+1}.pth"
            current_eer_path = os.path.join(args.output_dir, eer_model_name)
            torch.save(model.state_dict(), current_eer_path)
            if last_eer_path and os.path.exists(last_eer_path) and last_eer_path != current_eer_path:
                try: os.remove(last_eer_path)
                except: pass
            last_eer_path = current_eer_path
            print(f"--> Saved! New Best Dev EER: {best_val_eer:.4f}% -> {eer_model_name}")
            improved = True

        if improved:
            pc = 0
        else:
            pc += 1
            print(f"--- No improvement in dev metrics. Patience: {pc}/{args.patience} ---")
            if pc >= args.patience:
                print(f"Early stopping at epoch {epoch+1}!")
                break

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_root", type=str, default=r"data/features/for_normalized")
    parser.add_argument("--output_dir", type=str, default="checkpoints_FoR_Norm")
    parser.add_argument("--architecture", type=str, required=True, choices=["orijinal", "orijinal_ocsoftmax", "transformer", "conformer"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())
