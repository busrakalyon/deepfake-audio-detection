import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torchaudio.models import Conformer

class ASPLayer(nn.Module):
    def __init__(self, input_dim, bottle_neck_dim=128):
        super(ASPLayer, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, bottle_neck_dim),
            nn.Tanh(),
            nn.Linear(bottle_neck_dim, input_dim),
            nn.Softmax(dim=1)
        )

    def forward(self, x, return_attention=False):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        attn_logits = self.attention[:-1](x)
        weights = F.softmax(attn_logits, dim=1)
        mu = torch.sum(weights * x, dim=1)
        var = torch.sum(weights * (x**2), dim=1) - mu**2
        std = torch.sqrt(var.clamp(min=1e-9))
        output = torch.cat([mu, std], dim=-1)
        if return_attention:
            return output, weights
        return output

class OCSoftmax(nn.Module):
    def __init__(self, feat_dim=256, r_real=0.9, r_fake=0.5, alpha=20.0):
        super(OCSoftmax, self).__init__()
        self.feat_dim = feat_dim
        self.r_real = r_real
        self.r_fake = r_fake
        self.alpha = alpha
        self.center = nn.Parameter(torch.randn(1, self.feat_dim))
        nn.init.kaiming_uniform_(self.center, a=math.sqrt(5))

    def forward(self, x, labels=None):
        w = F.normalize(self.center, p=2, dim=1)
        x = F.normalize(x, p=2, dim=1)
        scores = F.linear(x, w).squeeze(1)
        if labels is not None:
            loss = torch.where(
                labels == 0,
                torch.log(1 + torch.exp(self.alpha * (self.r_real - scores))),
                torch.log(1 + torch.exp(self.alpha * (scores - self.r_fake)))
            ).mean()
            return loss, scores
        return scores

class OrijinalModel(nn.Module):
    def __init__(self, input_dim=1024, num_classes=2, drop_prob=0.5):
        super(OrijinalModel, self).__init__()
        self.num_models = 4
        self.t_asp_layers = nn.ModuleList([ASPLayer(input_dim) for _ in range(self.num_models)])
        self.l_asp = ASPLayer(input_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(input_dim * 4, 256),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(256, num_classes)
        )

    def forward(self, f1, f2, f3, f4, labels=None, return_attention=False):
        inputs = [f1, f2, f3, f4]
        model_features = []
        for i in range(self.num_models):
            r_i = self.t_asp_layers[i](inputs[i])
            model_features.append(r_i.unsqueeze(1))
        all_r = torch.cat(model_features, dim=1)
        if return_attention:
            embedding, asp_weights = self.l_asp(all_r, return_attention=True)
            logits = self.classifier(embedding)
            return logits, asp_weights
        else:
            embedding = self.l_asp(all_r)
            logits = self.classifier(embedding)
            if labels is not None:
                loss = F.cross_entropy(logits, labels)
                return loss, logits
            return logits

class OCSoftmaxModel(nn.Module):
    def __init__(self, input_dim=1024, embedding_dim=256, drop_prob=0.5, r_real=0.9, r_fake=0.5, alpha=20.0):
        super(OCSoftmaxModel, self).__init__()
        self.num_models = 4
        self.t_asp_layers = nn.ModuleList([ASPLayer(input_dim) for _ in range(self.num_models)])
        self.l_asp = ASPLayer(input_dim * 2)
        self.projection = nn.Sequential(
            nn.Linear(input_dim * 4, embedding_dim * 2),
            nn.BatchNorm1d(embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self.oc_softmax = OCSoftmax(feat_dim=embedding_dim, r_real=r_real, r_fake=r_fake, alpha=alpha)

    def forward(self, f1, f2, f3, f4, labels=None, return_attention=False):
        inputs = [f1, f2, f3, f4]
        asp_outputs = []
        for i in range(self.num_models):
            r_i = self.t_asp_layers[i](inputs[i])
            asp_outputs.append(r_i.unsqueeze(1))
        all_r = torch.cat(asp_outputs, dim=1)
        if return_attention:
            l_asp_out, asp_weights = self.l_asp(all_r, return_attention=True)
            embedding = self.projection(l_asp_out)
        else:
            l_asp_out = self.l_asp(all_r)
            embedding = self.projection(l_asp_out)
            asp_weights = None
        if labels is not None:
            loss, scores = self.oc_softmax(embedding, labels)
            if return_attention: return loss, scores, asp_weights
            return loss, scores
        else:
            scores = self.oc_softmax(embedding)
            if return_attention: return scores, asp_weights
            return scores

class TransformerModel(nn.Module):
    def __init__(self, input_dim=1024, embedding_dim=256, drop_prob=0.5, r_real=0.9, r_fake=0.5, alpha=20.0):
        super(TransformerModel, self).__init__()
        self.num_models = 4
        self.t_asp_layers = nn.ModuleList([ASPLayer(input_dim) for _ in range(self.num_models)])
        encoder_layer = nn.TransformerEncoderLayer(d_model=input_dim * 2, nhead=8, dim_feedforward=input_dim * 2, dropout=drop_prob, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.l_asp = ASPLayer(input_dim * 2)
        self.projection = nn.Sequential(
            nn.Linear(input_dim * 4, embedding_dim * 2),
            nn.BatchNorm1d(embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self.oc_softmax = OCSoftmax(feat_dim=embedding_dim, r_real=r_real, r_fake=r_fake, alpha=alpha)

    def forward(self, f1, f2, f3, f4, labels=None, return_attention=False):
        inputs = [f1, f2, f3, f4]
        asp_outputs = []
        for i in range(self.num_models):
            r_i = self.t_asp_layers[i](inputs[i])
            asp_outputs.append(r_i.unsqueeze(1))
        all_r = torch.cat(asp_outputs, dim=1)
        trans_out = self.transformer(all_r)
        if return_attention:
            l_asp_out, asp_weights = self.l_asp(trans_out, return_attention=True)
            embedding = self.projection(l_asp_out)
        else:
            l_asp_out = self.l_asp(trans_out)
            embedding = self.projection(l_asp_out)
            asp_weights = None
        if labels is not None:
            loss, scores = self.oc_softmax(embedding, labels)
            if return_attention: return loss, scores, asp_weights
            return loss, scores
        else:
            scores = self.oc_softmax(embedding)
            if return_attention: return scores, asp_weights
            return scores

class ConformerModel(nn.Module):
    def __init__(self, input_dim=1024, embedding_dim=256, drop_prob=0.5, r_real=0.9, r_fake=0.5, alpha=20.0):
        super(ConformerModel, self).__init__()
        self.num_models = 4
        self.t_asp_layers = nn.ModuleList([ASPLayer(input_dim) for _ in range(self.num_models)])
        self.conformer = Conformer(input_dim=input_dim * 2, num_heads=8, ffn_dim=input_dim * 2, num_layers=1, depthwise_conv_kernel_size=3, dropout=drop_prob)
        self.l_asp = ASPLayer(input_dim * 2)
        self.projection = nn.Sequential(
            nn.Linear(input_dim * 4, embedding_dim * 2),
            nn.BatchNorm1d(embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self.oc_softmax = OCSoftmax(feat_dim=embedding_dim, r_real=r_real, r_fake=r_fake, alpha=alpha)

    def forward(self, f1, f2, f3, f4, labels=None, return_attention=False):
        inputs = [f1, f2, f3, f4]
        asp_outputs = []
        for i in range(self.num_models):
            r_i = self.t_asp_layers[i](inputs[i])
            asp_outputs.append(r_i.unsqueeze(1))
        all_r = torch.cat(asp_outputs, dim=1)
        lengths = torch.full((all_r.size(0),), all_r.size(1), dtype=torch.long, device=all_r.device)
        conf_out, _ = self.conformer(all_r, lengths)
        if return_attention:
            l_asp_out, asp_weights = self.l_asp(conf_out, return_attention=True)
            embedding = self.projection(l_asp_out)
        else:
            l_asp_out = self.l_asp(conf_out)
            embedding = self.projection(l_asp_out)
            asp_weights = None
        if labels is not None:
            loss, scores = self.oc_softmax(embedding, labels)
            if return_attention: return loss, scores, asp_weights
            return loss, scores
        else:
            scores = self.oc_softmax(embedding)
            if return_attention: return scores, asp_weights
            return scores

def get_model(architecture, input_dim=1024):
    if architecture == "orijinal":
        return OrijinalModel(input_dim=input_dim)
    elif architecture == "orijinal_ocsoftmax":
        return OCSoftmaxModel(input_dim=input_dim)
    elif architecture == "transformer":
        return TransformerModel(input_dim=input_dim)
    elif architecture == "conformer":
        return ConformerModel(input_dim=input_dim)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
