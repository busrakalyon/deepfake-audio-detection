import os
import subprocess
import sys

def main():
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extract_features_center_crop.py")
    models = ["wavlm", "xls-r"]
    partitions = ["train", "dev", "eval"]
    layers = ["6", "10"]
    batch_size = "8" # Prevent Windows PageFile from eating last 14GB of disk space

    for model in models:
        for part in partitions:
            print(f"==================================================")
            print(f"Extracting: {model.upper()} | {part.upper()} | Layers: {layers}")
            cmd = [
                sys.executable, script,
                "--model_type", model,
                "--partition", part,
                "--batch_size", batch_size,
                "--layer_indices"
            ] + layers + ["--fp16"]

            subprocess.run(cmd, check=True)
            print(f"Finished {model} {part}!")

if __name__ == '__main__':
    main()
