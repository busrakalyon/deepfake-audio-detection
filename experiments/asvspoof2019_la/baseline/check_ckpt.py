import torch
import sys
from fusion_model import FusionDeepfakeDetector

def check():
    model = FusionDeepfakeDetector(num_classes=2)
    checkpoint_path = r"models/asvspoof2019/baseline/checkpoints_fusion_LA_seed_25/best_fusion_model_LA.pth"
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            print("Loaded 'model_state_dict' from checkpoint dict.")
        else:
            state_dict = checkpoint
            print("Loaded checkpoint directly as state_dict.")

        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=True)
        if len(missing_keys) == 0 and len(unexpected_keys) == 0:
            print("MATCH: Checkpoint keys exactly match the model.")
        else:
            print("MISMATCH")
            print("Missing keys:", missing_keys)
            print("Unexpected keys:", unexpected_keys)
    except Exception as e:
        print("ERROR:", e)

if __name__ == "__main__":
    check()
