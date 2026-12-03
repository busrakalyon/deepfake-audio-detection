import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torchaudio.models import Conformer

class ASPLayer(nn.Module):
    """
    Attentive Statistical Pooling (ASP) Layer
    """
    def __init__(self, input_dim, bottle_neck_dim=128):
        super(ASPLayer, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, bottle_neck_dim),
            nn.Tanh(),
            nn.Linear(bottle_neck_dim, input_dim),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        if x.dim() == 2: x = x.unsqueeze(1)
        attn_logits = self.attention[:-1](x)
        weights = F.softmax(attn_logits, dim=1)
        mu = torch.sum(weights * x, dim=1)
        var = torch.sum(weights * (x**2), dim=1) - mu**2
        std = torch.sqrt(var.clamp(min=1e-9))
        return torch.cat([mu, std], dim=-1)

class OCSoftmax(nn.Module):
    """
    One-Class Softmax (OC-Softmax) Head
    """
    def __init__(self, feat_dim=256, r_real=0.9, r_fake=0.5, alpha=20.0):
        super(OCSoftmax, self).__init__()
        self.feat_dim = feat_dim
        self.r_real = r_real
        self.r_fake = r_fake
        self.alpha = alpha

        # Sadece 1 adet "Gercek" sinifi temsil eden merkez noktasi
        self.center = nn.Parameter(torch.randn(1, self.feat_dim))
        nn.init.kaiming_uniform_(self.center, a=math.sqrt(5))

    def forward(self, x, labels=None):
        w = F.normalize(self.center, p=2, dim=1) # (1, D)
        x = F.normalize(x, p=2, dim=1) # (B, D)
        scores = F.linear(x, w).squeeze(1) # (B,)

        if labels is not None:
            # labels == 0 -> Bonafide, labels == 1 -> Spoof
            loss = torch.where(
                labels == 0,
                torch.log(1 + torch.exp(self.alpha * (self.r_real - scores))),
                torch.log(1 + torch.exp(self.alpha * (scores - self.r_fake)))
            ).mean()
            return loss, scores
        return scores

class FusionDeepfakeDetector(nn.Module):
    """
    Gelecek Nesil Hibrit Mimari:
    [WavLM L6/L10, XLS-R L6/L10] -> 4x T-ASP
    -> Conformer Block (CNN + Transformer Encoder) -> [Modeller arasi seste zamansal (temporal) ve global hiyerarsi]
    -> L-ASP (Layer Attention)
    -> Projection (Embedding)
    -> OC-Softmax (Merkezi itme/cekme)
    """
    def __init__(self, input_dim=1024, embedding_dim=256, drop_prob=0.2, r_real=0.9, r_fake=0.5, alpha=20.0):
        super(FusionDeepfakeDetector, self).__init__()
        self.num_models = 4

        # 1. T-ASP Layers
        self.t_asp_layers = nn.ModuleList([ASPLayer(input_dim) for _ in range(self.num_models)])

        # 2. Conformer Block (YENI DEGISIM)
        # Orijinal Transformer ile yanyana kiyaslanabilmesi icin boyutlar ve kafa sayilari milimi milimine ayni
        self.conformer = Conformer(
            input_dim=input_dim * 2,          # 2048 boyut
            num_heads=8,                      # 8-Heads, Transformer projemizdeki gibi ayni!
            ffn_dim=input_dim * 2,            # 2048 boyut
            num_layers=1,                     # 1 Katman
            depthwise_conv_kernel_size=3,     # Conformer'a ozel temporal bilgi goren CNN kerneli (Sequence length = 4 oldugu icin 3 kernel ideal)
            dropout=drop_prob,
        )

        # 3. L-ASP Layer
        self.l_asp = ASPLayer(input_dim * 2)

        # 4. Dense Projection Head
        self.projection = nn.Sequential(
            nn.Linear(input_dim * 4, embedding_dim * 2),  # 4096 -> 512
            nn.BatchNorm1d(embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(embedding_dim * 2, embedding_dim),  # 512 -> 256
            nn.BatchNorm1d(embedding_dim),
        )

        # 5. OC-Softmax Loss Head
        self.oc_softmax = OCSoftmax(feat_dim=embedding_dim, r_real=r_real, r_fake=r_fake, alpha=alpha)

    def forward(self, f1, f2, f3, f4, labels=None):
        inputs = [f1, f2, f3, f4]
        asp_outputs = []
        for i in range(self.num_models):
            if inputs[i].dim() == 2:
                inputs[i] = inputs[i].unsqueeze(1)
            r_i = self.t_asp_layers[i](inputs[i])
            asp_outputs.append(r_i.unsqueeze(1))

        # (B, 4, 2048)
        all_r = torch.cat(asp_outputs, dim=1)

        # Conformer Block (Çapraz Model Etkilesimi + Evrisimsel Yakalayici)
        lengths = torch.full((all_r.size(0),), all_r.size(1), dtype=torch.long, device=all_r.device)
        conf_out, _ = self.conformer(all_r, lengths)

        # L-ASP over the sequence
        l_asp_out = self.l_asp(conf_out)

        # Embedding projection
        embedding = self.projection(l_asp_out)

        # OC-Softmax Head
        if labels is not None:
            loss, scores = self.oc_softmax(embedding, labels)
            return loss, scores
        else:
            scores = self.oc_softmax(embedding)
            return scores
