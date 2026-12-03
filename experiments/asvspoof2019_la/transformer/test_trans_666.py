import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Setup paths
sys.path.append(r"experiments/asvspoof2019_la/eval_metrics")
import eval_metrics as em

sys.path.append(r"experiments/asvspoof2019_la/transformer")
import fusion_model as fm

# Config
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
m = fm.FusionDeepfakeDetector(input_dim=1024, embedding_dim=256, drop_prob=0.1).to(device)
m.load_state_dict(torch.load(r"models/asvspoof2019/transformer/checkpoints_trans_OC_LA_seed_666_B16/best_model_eer_epoch2.pth", map_location=device, weights_only=False))
m.eval()

proto = r"data/raw/asvspoof2019/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"
df = pd.read_csv(proto, sep=r'\s+', header=None)
keys = df[4].values

class DS(Dataset):
    def __init__(self, f_root):
        self.f_root=f_root
        self.files=df[1].values
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        fname=self.files[idx]
        pts=[os.path.join(self.f_root, f'Layer{l}/{mod}/eval/{fname}.pt') for l,mod in [(6,'wavlm'),(10,'wavlm'),(6,'xls-r'),(10,'xls-r')]]
        feats=[]
        for p in pts:
            if not os.path.exists(p): p=p.replace('.pt','.flac.pt')
            f=torch.load(p, weights_only=False)['feature']
            if f.dim()==3: f=f.squeeze(0)
            if f.shape[0]>200: f=f[:200]
            elif f.shape[0]<200: f=torch.cat([f,torch.zeros(200-f.shape[0],1024)])
            feats.append(f)
        return feats[0], feats[1], feats[2], feats[3]

dl = DataLoader(DS(r"data/features/asvspoof2019_la"), batch_size=64)
scores = []
with torch.no_grad():
    for f1, f2, f3, f4 in tqdm(dl, desc="Testing Trans-666"):
        sc = m(f1.to(device), f2.to(device), f3.to(device), f4.to(device))
        scores.extend(sc.cpu().numpy().flatten())

sc=np.array(scores)
eer, _ = em.compute_eer(sc[keys=='bonafide'], sc[keys=='spoof'])
print(f"\nTransformer Seed 666 EER: {eer*100:.4f}%")
