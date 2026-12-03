import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ASPLayer(nn.Module):
    """
    Attentive Statistical Pooling (ASP) Layer
    T-ASP (Temporal) and L-ASP (Layer/Model) pooling
    Dikkat score'larına göre ağırlıklı ortalama ve standart sapmayı hesaplar.
    """
    def __init__(self, input_dim, bottle_neck_dim=128):
        super(ASPLayer, self).__init__()
        # Attention network: e = V^T * tanh(W * x + b) + b'
        self.attention = nn.Sequential(
            nn.Linear(input_dim, bottle_neck_dim),
            nn.Tanh(),
            nn.Linear(bottle_neck_dim, input_dim),
            nn.Softmax(dim=1)
        )

    def forward(self, x, return_attention=False):
        # x: (Batch, SequenceLength, Dim)
        if x.dim() == 2:
            x = x.unsqueeze(1)

        attn_logits = self.attention[:-1](x)  # Softmax hariç
        weights = F.softmax(attn_logits, dim=1)  # (Batch, SeqLen, Dim)

        # Weighted Pooling
        mu = torch.sum(weights * x, dim=1)
        var = torch.sum(weights * (x**2), dim=1) - mu**2
        std = torch.sqrt(var.clamp(min=1e-9))

        output = torch.cat([mu, std], dim=-1)

        if return_attention:
            return output, weights
        else:
            return output

class OCSoftmax(nn.Module):
    """
    One-Class Softmax (OC-Softmax) Head
    Referans: OC-Softmax makalesi (ASVspoof state-of-the-art)
    Amac: Gercek sesleri x vektorunun merkezine dogru cekerken, sahte sesleri disariya iter.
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
    Hibrit Mimari Orijinal Entegreli:
    [WavLM L6/L10, XLS-R L6/L10] -> 4x T-ASP
    -> Multi-Head Self-Attention (Transformer Encoder) -> [Modeller arasi diller konusur]
    -> L-ASP (Layer Attention)
    -> Projection (Embedding)
    -> OC-Softmax (Merkezi itme/cekme)
    """
    def __init__(self, input_dim=1024, embedding_dim=256, drop_prob=0.2, r_real=0.9, r_fake=0.5, alpha=20.0):
        super(FusionDeepfakeDetector, self).__init__()
        self.num_models = 4  # 2 model * 2 layer

        # 1. T-ASP Layers (Zamansal havuzlama)
        self.t_asp_layers = nn.ModuleList([ASPLayer(input_dim) for _ in range(self.num_models)])

        # 2. Multi-Head Self-Attention (Transformer Encoder)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim * 2,  # 2048 boyut
            nhead=8,
            dim_feedforward=input_dim * 2,
            dropout=drop_prob,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # 3. L-ASP Layer (Model ici dikkat - YENIDEN KULLANIM)
        self.l_asp = ASPLayer(input_dim * 2)

        # 4. Dense Projection Head (Birlestirme)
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

    def forward(self, f1, f2, f3, f4, labels=None, return_attention=False):
        inputs = [f1, f2, f3, f4]

        asp_outputs = []
        for i in range(self.num_models):
            if inputs[i].dim() == 2:
                inputs[i] = inputs[i].unsqueeze(1)
            r_i = self.t_asp_layers[i](inputs[i])
            asp_outputs.append(r_i.unsqueeze(1))

        all_r = torch.cat(asp_outputs, dim=1) # (B, 4, 2048)

        # Transformer Self-Attention (Çapraz Model Etkilesimi)
        trans_out = self.transformer(all_r)

        if return_attention:
            l_asp_out, asp_weights = self.l_asp(trans_out, return_attention=True)
            embedding = self.projection(l_asp_out)
        else:
            l_asp_out = self.l_asp(trans_out)
            embedding = self.projection(l_asp_out)
            asp_weights = None

        if labels is not None:
            # Egitim sirasinda veya loss hesaplanmak istendiginde (loss, scores) doner
            loss, scores = self.oc_softmax(embedding, labels)
            if return_attention: return loss, scores, asp_weights
            return loss, scores
        else:
            # Sadece inference yapilirken scores (B,) doner
            scores = self.oc_softmax(embedding)
            if return_attention: return scores, asp_weights
            return scores
