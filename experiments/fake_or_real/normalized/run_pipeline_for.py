import subprocess
import os
import glob
import sys
import numpy as np
import pandas as pd
from itertools import combinations
from torch.utils.data import DataLoader
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# ── CONFIG ────────────────────────────────────────────────────────────────────
SEEDS         = [27, 666, 13, 7777]
ARCHITECTURES = ["orijinal", "orijinal_ocsoftmax", "transformer", "conformer"]
FEATURE_ROOT  = r"data/features/for_normalized"
DATA_ROOT     = r"data/raw/for_normalized"
CKPT_BASE     = "checkpoints_FoR_Norm"
SCORE_DIR     = "scores_FoR_Norm"
REPORT_DIR    = os.path.join("outputs", "for_normalized")
RESULT_SINGLE = os.path.join(REPORT_DIR, "result_for_single.txt")
RESULT_ENS    = os.path.join(REPORT_DIR, "result_for_ensemble.txt")
EVAL_BATCH    = 64
# ─────────────────────────────────────────────────────────────────────────────


def find_best_ckpt(arch, seed):
    """Return path to best EER checkpoint, fallback to best Loss."""
    ckpt_dir = os.path.join(CKPT_BASE, f"{arch}_seed_{seed}")
    for pattern in ["best_model_eer_epoch*.pth", "best_model_loss_epoch*.pth"]:
        matches = glob.glob(os.path.join(ckpt_dir, pattern))
        if matches:
            return matches[0]
    return None


def find_ckpt_by_type(arch, seed, ckpt_type="eer"):
    """Return path to checkpoint of given type: 'eer' or 'loss'."""
    ckpt_dir = os.path.join(CKPT_BASE, f"{arch}_seed_{seed}")
    pattern = f"best_model_{ckpt_type}_epoch*.pth"
    matches = glob.glob(os.path.join(ckpt_dir, pattern))
    return matches[0] if matches else None


def load_scores(arch, seed, suffix="eer"):
    """Load (scores, labels, filenames) from saved score file.
    suffix: 'eer' or 'loss' — matches the _eer_scores.txt / _loss_scores.txt naming.
    """
    score_file = os.path.join(SCORE_DIR,
                              f"{arch}_seed_{seed}_{suffix}_scores.txt")
    if not os.path.exists(score_file):
        return None, None, None
    scores, labels, fnames = [], [], []
    with open(score_file) as f:
        for line in f:
            parts = line.strip().split()
            fnames.append(parts[0])
            scores.append(float(parts[1]))
            labels.append(0 if parts[2] == 'bonafide' else 1)
    return np.array(scores), np.array(labels), fnames


def compute_eer(scores, labels):
    """EER via sklearn roc_curve. Higher score = bonafide (label 0)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=0)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = fpr[idx] * 100
    threshold = thresholds[idx]
    return eer, threshold


def compute_metrics(scores, labels, threshold):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    y_pred = np.where(scores >= threshold, 0, 1)
    acc  = accuracy_score(labels, y_pred) * 100
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, y_pred, average='binary', pos_label=1, zero_division=0)
    return acc, prec * 100, rec * 100, f1 * 100


# ── PHASE 1: FEATURE EXTRACTION ───────────────────────────────────────────────
def phase_extract():
    print("\n>>> Phase 1: Feature Extraction")
    for model_type in ["wavlm", "xls-r"]:
        for part in ["train", "dev", "eval"]:
            subprocess.run([
                sys.executable, os.path.join(current_dir, "extract_features_for.py"),
                "--model_type", model_type,
                "--partition", part,
                "--layer_indices", "6", "10",
                "--compress_quantize8",
                "--data_root", DATA_ROOT,
                "--output_dir", FEATURE_ROOT
            ], check=True)


# ── PHASE 2: TRAINING ─────────────────────────────────────────────────────────
def phase_train():
    print("\n>>> Phase 2: Training")
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            print(f"\n>>> Architecture: {arch.upper()} | Seed: {seed}")
            subprocess.run([
                sys.executable, os.path.join(current_dir, "train_for.py"),
                "--architecture", arch,
                "--seed", str(seed),
                "--epochs", "20",
                "--feature_root", FEATURE_ROOT,
                "--output_dir", CKPT_BASE
            ], check=True)


# ── PHASE 3b: TESTING WITH LOSS CHECKPOINTS ───────────────────────────────────
def phase_test_loss():
    """Run test_for.py using best_loss checkpoints, save as _loss_scores.txt."""
    print("\n>>> Phase 3b: Testing with LOSS Checkpoints")
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            ckpt = find_ckpt_by_type(arch, seed, "loss")
            if not ckpt:
                print(f"  [SKIP] No loss checkpoint: {arch} seed {seed}")
                continue
            score_file = os.path.join(SCORE_DIR,
                                      f"{arch}_seed_{seed}_loss_scores.txt")
            if os.path.exists(score_file):
                print(f"  [SKIP] Loss scores already exist: {arch} seed {seed}")
                continue
            subprocess.run([
                sys.executable, os.path.join(current_dir, "test_for.py"),
                "--architecture", arch,
                "--seed", str(seed),
                "--checkpoint", ckpt,
                "--feature_root", FEATURE_ROOT,
                "--score_dir", SCORE_DIR,
                "--score_suffix", "loss"
            ], check=True)
            print(f"  [DONE] Loss scores saved: {arch} seed {seed}")


# ── PHASE 3: TESTING with EER checkpoints (save score files) ─────────────────
def phase_test():
    print("\n>>> Phase 3: Testing & Saving Scores (EER checkpoints)")
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            ckpt = find_ckpt_by_type(arch, seed, "eer")
            if not ckpt:
                print(f"  [SKIP] No EER checkpoint: {arch} seed {seed}")
                continue
            score_file = os.path.join(SCORE_DIR,
                                      f"{arch}_seed_{seed}_eer_scores.txt")
            if os.path.exists(score_file):
                print(f"  [SKIP] EER scores already exist: {arch} seed {seed}")
                continue
            subprocess.run([
                sys.executable, os.path.join(current_dir, "test_for.py"),
                "--architecture", arch,
                "--seed", str(seed),
                "--checkpoint", ckpt,
                "--feature_root", FEATURE_ROOT,
                "--score_dir", SCORE_DIR,
                "--score_suffix", "eer"
            ], check=True)


# ── HELPERS ───────────────────────────────────────────────────────────────────
def _collect_model_data(suffix):
    """Collect {key: (arch, seed, scores, labels, fnames)} for given suffix."""
    data = {}
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            scores, labels, fnames = load_scores(arch, seed, suffix)
            if scores is None:
                continue
            key = f"{arch}_seed_{seed}"
            data[key] = (arch, seed, scores, labels, fnames)
    return data


def _write_single_section(f, title, model_data, sep, dsep):
    f.write(f"\n{'#'*60}\n")
    f.write(f"  {title}\n")
    f.write(f"{'#'*60}\n\n")
    for key, (arch, seed, scores, labels, fnames) in model_data.items():
        eer, thr = compute_eer(scores, labels)
        acc, prec, rec, f1 = compute_metrics(scores, labels, thr)
        n = len(scores)
        f.write(f"  {key}\n")
        f.write(f"  {'-'*50}\n")
        f.write(f"    EER:       {eer:.4f}%\n")
        f.write(f"    Accuracy:  {acc:.2f}%\n")
        f.write(f"    Precision: {prec:.2f}%\n")
        f.write(f"    Recall:    {rec:.2f}%\n")
        f.write(f"    F1-Score:  {f1:.2f}%\n")
        f.write(f"    Trials:    {n}\n\n")
    return model_data


# ── PHASE 4: REPORTING ────────────────────────────────────────────────────────
def phase_report():
    print("\n>>> Phase 4: Generating Reports")

    # ── Collect all per-model scores ──────────────────────────────────────────
    # model_key → (arch, seed, scores, labels)
    model_data = _collect_model_data("eer")

    if not model_data:
        print("No EER score files found — run test phase first.")
        return

    # ─────────────────────── SINGLE MODEL REPORT ─────────────────────────────
    sep  = "-" * 60
    dsep = "=" * 60

    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(RESULT_SINGLE, "w", encoding="utf-8") as f:
        f.write("FoR DATASET - TEKİL MODEL SONUÇLARI (Best EER Checkpoint)\n")
        f.write(f"{dsep}\n\n")

        for key, (arch, seed, scores, labels, fnames) in model_data.items():
            eer, thr = compute_eer(scores, labels)
            acc, prec, rec, f1 = compute_metrics(scores, labels, thr)
            n = len(scores)

            f.write(f"MODEL: {key}\n")
            f.write(f"{dsep}\n")
            f.write(f"  EER:       {eer:.4f}%\n")
            f.write(f"  Accuracy:  {acc:.2f}%\n")
            f.write(f"  Precision: {prec:.2f}%\n")
            f.write(f"  Recall:    {rec:.2f}%\n")
            f.write(f"  F1-Score:  {f1:.2f}%\n")
            f.write(f"  Trials:    {n}\n")
            f.write(f"{sep}\n\n")
            print(f"  {key}: EER={eer:.4f}%  ACC={acc:.2f}%")

    print(f"\nSingle-model report → {RESULT_SINGLE}")

    # ─────────────────────── ENSEMBLE REPORT ─────────────────────────────────
    with open(RESULT_ENS, "w", encoding="utf-8") as f:
        f.write("FoR DATASET - ENSEMBLE SONUÇLARI\n")
        f.write(f"{dsep}\n\n")

        keys = list(model_data.keys())

        # ── Per-architecture ensemble ──────────────────────────────────────────
        f.write("MİMARİ BAZLI ENSEMBLE\n")
        f.write(f"{dsep}\n\n")

        for arch in ARCHITECTURES:
            arch_keys = [k for k in keys if k.startswith(arch + "_seed_")]
            if len(arch_keys) < 2:
                continue

            # All seed combinations for this architecture
            for r in range(2, len(arch_keys) + 1):
                for combo in combinations(arch_keys, r):
                    avg_scores = np.mean([model_data[k][2] for k in combo], axis=0)
                    ref_labels = model_data[combo[0]][3]
                    combo_name = " + ".join(c.split("_seed_")[1] for c in combo)
                    label = f"{arch} seeds [{combo_name}]"

                    eer, thr = compute_eer(avg_scores, ref_labels)
                    acc, prec, rec, f1 = compute_metrics(avg_scores, ref_labels, thr)
                    n = len(avg_scores)

                    f.write(f"MODEL: {label}\n")
                    f.write(f"  EER:       {eer:.4f}%\n")
                    f.write(f"  Accuracy:  {acc:.2f}%\n")
                    f.write(f"  Precision: {prec:.2f}%\n")
                    f.write(f"  Recall:    {rec:.2f}%\n")
                    f.write(f"  F1-Score:  {f1:.2f}%\n")
                    f.write(f"  Trials:    {n}\n")
                    f.write(f"{sep}\n\n")
                    print(f"  ENS [{label}]: EER={eer:.4f}%")

        # ── Cross-architecture ensemble (best seeds, 2-4 way) ──────────────────
        f.write("\nÇAPRAZ MİMARİ ENSEMBLE (Basit Ortalama)\n")
        f.write(f"{dsep}\n\n")

        # Find best seed per architecture (lowest EER)
        best_per_arch = {}
        for arch in ARCHITECTURES:
            arch_keys = [k for k in keys if k.startswith(arch + "_seed_")]
            if not arch_keys:
                continue
            best_k = min(arch_keys, key=lambda k: compute_eer(model_data[k][2],
                                                               model_data[k][3])[0])
            best_per_arch[arch] = best_k

        best_keys = list(best_per_arch.values())
        for r in range(2, len(best_keys) + 1):
            for combo in combinations(best_keys, r):
                avg_scores = np.mean([model_data[k][2] for k in combo], axis=0)
                ref_labels = model_data[combo[0]][3]
                label = " + ".join(combo)

                eer, thr = compute_eer(avg_scores, ref_labels)
                acc, prec, rec, f1 = compute_metrics(avg_scores, ref_labels, thr)
                n = len(avg_scores)

                f.write(f"MODEL: {label}\n")
                f.write(f"  EER:       {eer:.4f}%  ACC: {acc:.2f}%\n")
                f.write(f"  Precision: {prec:.2f}%  Recall: {rec:.2f}%  F1: {f1:.2f}%\n")
                f.write(f"  Trials:    {n}\n")
                f.write(f"{sep}\n\n")
                print(f"  CROSS [{label}]: EER={eer:.4f}%")

        # ── Exhaustive best combination search ─────────────────────────────────
        f.write("\nOTOMATİK EN İYİ KOMBİNASYON TARAMASI\n")
        f.write(f"{dsep}\n\n")

        for r in range(2, len(keys) + 1):
            best_combo, best_eer = None, float('inf')
            for combo in combinations(keys, r):
                avg_scores = np.mean([model_data[k][2] for k in combo], axis=0)
                ref_labels = model_data[combo[0]][3]
                eer, _ = compute_eer(avg_scores, ref_labels)
                if eer < best_eer:
                    best_eer = eer
                    best_combo = combo

            if best_combo:
                avg_scores = np.mean([model_data[k][2] for k in best_combo], axis=0)
                ref_labels = model_data[best_combo[0]][3]
                eer, thr = compute_eer(avg_scores, ref_labels)
                acc, prec, rec, f1 = compute_metrics(avg_scores, ref_labels, thr)
                label = " + ".join(best_combo)
                f.write(f"En iyi {r}'li: {label}\n")
                f.write(f"  EER: {eer:.4f}%  ACC: {acc:.2f}%  F1: {f1:.2f}%\n")
                f.write(f"{sep}\n\n")
                print(f"  BEST {r}-way: EER={eer:.4f}% — {label}")

    print(f"\nEnsemble report → {RESULT_ENS}")


# ── PHASE 4b: BOTH CHECKPOINTS COMPARISON REPORT ─────────────────────────────
def phase_report_both():
    """Generate a side-by-side comparison report for EER vs Loss checkpoints."""
    os.makedirs(REPORT_DIR, exist_ok=True)
    RESULT_EER  = os.path.join(REPORT_DIR, "FoR_result.txt")
    RESULT_COMP = os.path.join(REPORT_DIR, "FoR_result_comparison.txt")

    eer_data  = _collect_model_data("eer")
    loss_data = _collect_model_data("loss")

    if not eer_data and not loss_data:
        print("No score files found. Run test phases first.")
        return

    sep  = "-" * 70
    dsep = "=" * 70

    with open(RESULT_COMP, "w", encoding="utf-8") as f:
        f.write("FoR DATASET - EER CHECKPOINT vs LOSS CHECKPOINT KARŞILAŞTIRMASI\n")
        f.write(f"{dsep}\n")
        f.write(f"{'MODEL':<45} {'EER_ckpt EER%':>14} {'Loss_ckpt EER%':>15} {'Fark':>8}\n")
        f.write(f"{dsep}\n")

        all_keys = sorted(set(list(eer_data.keys()) + list(loss_data.keys())))
        print(f"\n{'MODEL':<45} {'EER_ckpt':>10} {'Loss_ckpt':>11} {'Fark':>7}")
        print(sep)

        for key in all_keys:
            eer_val  = None
            loss_val = None

            if key in eer_data:
                sc, lb, _ = eer_data[key][2], eer_data[key][3], eer_data[key][4]
                eer_val, _ = compute_eer(sc, lb)

            if key in loss_data:
                sc, lb, _ = loss_data[key][2], loss_data[key][3], loss_data[key][4]
                loss_val, _ = compute_eer(sc, lb)

            eer_str  = f"{eer_val:.4f}%"  if eer_val  is not None else "   N/A   "
            loss_str = f"{loss_val:.4f}%" if loss_val is not None else "   N/A   "

            if eer_val is not None and loss_val is not None:
                diff = loss_val - eer_val
                diff_str = f"{diff:+.4f}%"
                winner = "EER" if eer_val < loss_val else ("LOSS" if loss_val < eer_val else "TIE ")
            else:
                diff_str = "   N/A"
                winner = ""

            f.write(f"{key:<45} {eer_str:>14} {loss_str:>15} {diff_str:>8}  [{winner}]\n")
            print(f"  {key:<43} {eer_str:>10} {loss_str:>11} {diff_str:>8}  [{winner}]")

        f.write(f"\n{dsep}\n")
        f.write("NOT: Fark = Loss_ckpt_EER - EER_ckpt_EER. Pozitif = EER checkpointi daha iyi.\n")
        f.write(f"{dsep}\n\n")

        # ── Detailed section for each checkpoint type ──────────────────────────
        if eer_data:
            _write_single_section(f, "DETAYLI SONUÇLAR - Best EER Checkpoint",
                                  eer_data, sep, dsep)
        if loss_data:
            _write_single_section(f, "DETAYLI SONUÇLAR - Best Loss Checkpoint",
                                  loss_data, sep, dsep)

    print(f"\nKarsilastirma raporu -> {RESULT_COMP}")

    # Also write main FoR_result.txt with both sections
    with open(RESULT_EER, "w", encoding="utf-8") as f:
        f.write("FoR DATASET - TEKİL MODEL SONUÇLARI (Her İki Checkpoint)\n")
        f.write(f"{dsep}\n")
        if eer_data:
            _write_single_section(f, "Best EER Checkpoint Sonuçları", eer_data, sep, dsep)
        if loss_data:
            _write_single_section(f, "Best Loss Checkpoint Sonuçları", loss_data, sep, dsep)

    print(f"Ana sonuc dosyasi guncellendi -> {RESULT_EER}")


# ── ENTRY POINT ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_extract",   action="store_true",
                        help="Skip feature extraction (features already exist)")
    parser.add_argument("--skip_train",     action="store_true",
                        help="Skip training (checkpoints already exist)")
    parser.add_argument("--skip_test",      action="store_true",
                        help="Skip EER checkpoint testing (score files already exist)")
    parser.add_argument("--report_only",    action="store_true",
                        help="Only generate report from existing EER score files")
    parser.add_argument("--test_loss_only", action="store_true",
                        help="Run tests only for loss checkpoints, then report both")
    parser.add_argument("--report_both",    action="store_true",
                        help="Generate comparison report from existing EER+loss score files")
    args = parser.parse_args()

    if args.report_both:
        phase_report_both()
        sys.exit(0)

    if args.report_only:
        phase_report()
        sys.exit(0)

    if args.test_loss_only:
        phase_test_loss()
        phase_report_both()
        sys.exit(0)

    if not args.skip_extract:
        phase_extract()

    if not args.skip_train:
        phase_train()

    if not args.skip_test:
        phase_test()

    phase_report()
    print("\nAll done!")
