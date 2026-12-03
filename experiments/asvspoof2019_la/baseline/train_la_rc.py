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

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, '..', 'eval_metrics'))

# IMPORT YENI DATASET
from dataset_la_rc import LADatasetFusionRC
from fusion_model import FusionDeepfakeDetector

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

def validate_metrics(model, loader, device, criterion):
    model.eval()
    all_scores, all_labels = [], []
    total_loss = 0
    with torch.no_grad():
        for batch in loader:
            f1, f2, f3, f4, labels = batch
            f1, f2, f3, f4, labels = f1.to(device), f2.to(device), f3.to(device), f4.to(device), labels.to(device)
            out = model(f1, f2, f3, f4)
            loss = criterion(out, labels)
            total_loss += loss.item()

            scores = torch.softmax(out, dim=1)[:, 0]
            all_scores.extend(scores.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)

    if em is not None:
        all_scores, all_labels = np.array(all_scores), np.array(all_labels)
        bonafide = all_scores[all_labels == 0]
        spoof = all_scores[all_labels == 1]
        eer, _ = em.compute_eer(bonafide, spoof)
        eer = eer * 100
    else:
        eer = 0.0

    return avg_loss, eer

def train(args):
    set_seed(args.seed)
    args.output_dir = f"{args.output_dir}_seed_{args.seed}_B16"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    dr = args.data_root
    if os.path.exists(os.path.join(dr, "LA", "ASVspoof2019_LA_cm_protocols")):
        dr = os.path.join(dr, "LA")

    train_proto = os.path.join(dr, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.train.trn.txt")
    dev_proto = os.path.join(dr, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.dev.trl.txt")

    train_ds = LADatasetFusionRC(train_proto, args.feature_root, partition="train")
    dev_ds = LADatasetFusionRC(dev_proto, args.feature_root, partition="dev")

    # Speedup: Added num_workers and more efficient loaders
    tl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=4)
    dl = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = FusionDeepfakeDetector(input_dim=1024, num_classes=2, drop_prob=0.1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(tl))
    criterion = nn.CrossEntropyLoss()

    # AMP Speedup: Initializing GradScaler for float16 support
    scaler = torch.cuda.amp.GradScaler()

    best_val_loss = float('inf')
    best_val_eer = float('inf')
    pc = 0
    import glob

    last_loss_path = None
    last_eer_path = None

    for epoch in range(args.epochs):
        model.train()
        r_loss = 0
        pb = tqdm(tl, desc=f"Epoch {epoch+1} B{args.batch_size}-AMP-W4-LR5e-5")
        for batch in pb:
            if batch is None: continue
            f1, f2, f3, f4, labels = batch
            f1, f2, f3, f4, labels = f1.to(device), f2.to(device), f3.to(device), f4.to(device), labels.to(device)

            optimizer.zero_grad()

            # AMP Speedup: Automatic Mixed Precision (float16) forward pass
            with torch.cuda.amp.autocast():
                out = model(f1, f2, f3, f4)
                loss = criterion(out, labels)

            # AMP Speedup: Backward pass with scaling
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            scheduler.step()
            r_loss += loss.item()
            pb.set_postfix(train_loss=r_loss/(pb.n+1))

        v_loss, v_eer = validate_metrics(model, dl, device, criterion)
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
            if pc >= args.patience: break

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=r"data/raw/asvspoof2019")
    parser.add_argument("--feature_root", type=str, default=r"data/features/asvspoof2019_la")
    parser.add_argument("--output_dir", type=str, default="checkpoints_fusion_LA_B16")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())
