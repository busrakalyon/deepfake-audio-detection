import subprocess
import os
import sys

seeds = [27, 666, 13, 7777]
architectures = ["orijinal", "orijinal_ocsoftmax", "transformer", "conformer"]

def run_command(cmd_list):
    print(f"Running: {' '.join(cmd_list)}")
    subprocess.run(cmd_list, check=True)

if __name__ == "__main__":
    # 1. Feature Extraction
    print("Starting feature extraction (2sec dataset)...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_feat_dir = r"data/features/for_original_2s"
    data_root_2sec = r"data/raw/for_original_2s"

    for model_type in ["wavlm", "xls-r"]:
        for part in ["train", "dev", "eval"]:
            subprocess.run([
                sys.executable, os.path.join(script_dir, "extract_features_for.py"),
                "--model_type", model_type,
                "--partition", part,
                "--layer_indices", "6", "10",
                "--fp16",
                "--data_root", data_root_2sec,
                "--output_dir", base_feat_dir,
            ], check=True)

    # 2. Training and Testing
    print("Starting training and testing (2sec dataset)...")
    for arch in architectures:
        for seed in seeds:
            print(f"\n>>> Architecture: {arch.upper()} | Seed: {seed}")

            # Training
            subprocess.run([
                sys.executable, os.path.join(script_dir, "train_for.py"),
                "--architecture", arch,
                "--seed", str(seed),
                "--epochs", "20",
                "--feature_root", base_feat_dir,
                "--output_dir", "checkpoints_FoR_2sec_improved"
            ], check=True)

            # Find best checkpoint
            ckpt_dir = os.path.join("checkpoints_FoR_2sec_improved", f"{arch}_seed_{seed}")
            ckpt_path = os.path.join(ckpt_dir, "best_model_eer.pth")
            if not os.path.exists(ckpt_path):
                ckpt_path = os.path.join(ckpt_dir, "best_model_loss.pth")

            if os.path.exists(ckpt_path):
                # Testing
                subprocess.run([
                    sys.executable, os.path.join(script_dir, "test_for.py"),
                    "--architecture", arch,
                    "--seed", str(seed),
                    "--checkpoint", ckpt_path,
                    "--feature_root", base_feat_dir,
                    "--score_dir", "scores_FoR_2sec"
                ], check=True)
            else:
                print(f"Warning: No checkpoint found for {arch} seed {seed}")

    print("\nTwo-second experiments complete. See the summary in the score directory.")
