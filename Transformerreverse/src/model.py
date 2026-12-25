"""Route encoder (§5.2), SupCon loss (§5.3), checkpoint I/O, and embedding with mirror TTA."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from . import config as C
from . import data as D


class RouteEncoder(nn.Module):
    """Encode frame sequences as unit-norm route fingerprints."""

    def __init__(self, n_feat=C.N_FEAT, d_model=C.D_MODEL, n_layers=C.N_LAYERS, n_heads=C.N_HEADS,
                 d_ff=C.D_FF, dropout=C.DROPOUT, emb_dim=C.EMB_DIM, max_len=C.WINDOW,
                 temporal=False):
        super().__init__()
        self.cfg = dict(n_feat=n_feat, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff,
                        dropout=dropout, emb_dim=emb_dim, max_len=max_len, temporal=temporal)
        self.inp = nn.Linear(n_feat, d_model)
        self.temporal_stem = None
        if temporal:
            self.temporal_stem = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2,
                                           groups=d_model, bias=False)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, max_len + 1, d_model))  # learned: windows are onset-aligned
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        head_width = 3 * d_model if temporal else d_model
        self.head = nn.Sequential(nn.Linear(head_width, d_model), nn.GELU(), nn.Linear(d_model, emb_dim))

    def forward(self, x, mask):
        """x: (B, T, n_feat) standardized; mask: (B, T) True = real frame."""
        B, T, _ = x.shape
        if self.temporal_stem is None:
            frames = self.inp(x)
        else:
            missing = ~mask.unsqueeze(-1)
            frames = self.inp(x.masked_fill(missing, 0)).masked_fill(missing, 0)
            if T:
                local = self.temporal_stem(frames.transpose(1, 2)).transpose(1, 2)
                frames = (frames + Fn.gelu(local)).masked_fill(missing, 0)
        h = torch.cat([self.cls.expand(B, -1, -1), frames], dim=1) + self.pos[:, :T + 1]
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), ~mask], dim=1)
        h = self.encoder(h, src_key_padding_mask=pad)
        pooled = self.norm(h[:, 0])
        if self.temporal_stem is not None:
            frames = self.norm(h[:, 1:]).masked_fill(missing, 0)
            count = mask.sum(dim=1, keepdim=True).clamp_min(1)
            mean = frames.sum(dim=1) / count
            centered = (frames - mean.unsqueeze(1)).masked_fill(missing, 0)
            variance = centered.square().sum(dim=1) / count
            # Smooth the square root at zero variance, including single-frame routes.
            std = (variance + 1e-6).sqrt() - 1e-3
            pooled = torch.cat([pooled, mean, std], dim=-1)
        return Fn.normalize(self.head(pooled), dim=-1)


class AttentiveStatsPooling(nn.Module):
    """Attention-weighted mean and standard deviation over valid frames."""

    def __init__(self, d_model):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1))

    def forward(self, h, mask):
        logits = self.attn(h).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(logits, dim=1).unsqueeze(-1)
        mean = (h * w).sum(dim=1)
        var = ((h - mean.unsqueeze(1)).square() * w).sum(dim=1)
        return torch.cat([mean, (var + 1e-6).sqrt()], dim=-1)


class SEResBlock1D(nn.Module):
    """Dilated 1D residual conv block with Squeeze-and-Excitation channel gating."""

    def __init__(self, channels, kernel_size=3, dilation=1, dropout=C.DROPOUT):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.se = nn.Sequential(
            nn.Linear(channels, channels // 4), nn.GELU(), nn.Linear(channels // 4, channels), nn.Sigmoid(),
        )

    def forward(self, x, mask_f):
        h = Fn.gelu(self.bn1(self.conv1(x))) * mask_f
        h = self.drop(h)
        h = self.bn2(self.conv2(h)) * mask_f
        s = self.se(h.sum(dim=2) / mask_f.sum(dim=2).clamp_min(1.0)).unsqueeze(-1)
        return Fn.gelu(x + h * s) * mask_f


class ECAPARouteNet(nn.Module):
    """Multi-scale dilated 1D SE-ResNet + Attentive Statistics Pooling (D10, ~0.6M params)."""

    def __init__(self, n_feat=C.N_FEAT_JERK, channels=C.ECAPA_CHANNELS, emb_dim=C.EMB_DIM, dropout=C.DROPOUT):
        super().__init__()
        self.cfg = dict(arch="ecapa", n_feat=n_feat, channels=channels, emb_dim=emb_dim, dropout=dropout)
        self.stem = nn.Sequential(
            nn.Conv1d(n_feat, channels, kernel_size=5, padding=2), nn.BatchNorm1d(channels), nn.GELU(),
        )
        self.b1 = SEResBlock1D(channels, kernel_size=3, dilation=1, dropout=dropout)
        self.b2 = SEResBlock1D(channels, kernel_size=3, dilation=2, dropout=dropout)
        self.b3 = SEResBlock1D(channels, kernel_size=3, dilation=3, dropout=dropout)
        self.mfa = nn.Conv1d(3 * channels, 2 * channels, kernel_size=1)
        self.asp = AttentiveStatsPooling(2 * channels)
        self.head = nn.Sequential(
            nn.LayerNorm(4 * channels), nn.Linear(4 * channels, channels), nn.GELU(), nn.Linear(channels, emb_dim),
        )

    def forward(self, x, mask):
        mask_f = mask.unsqueeze(1).to(x.dtype)
        h0 = self.stem(x.transpose(1, 2) * mask_f) * mask_f
        h1 = self.b1(h0, mask_f)
        h2 = self.b2(h1, mask_f)
        h3 = self.b3(h2, mask_f)
        cat = Fn.gelu(self.mfa(torch.cat([h1, h2, h3], dim=1))) * mask_f
        return Fn.normalize(self.head(self.asp(cat.transpose(1, 2), mask)), dim=-1)


def supcon_loss(z, labels, tau):
    """Supervised contrastive loss (Khosla et al. 2020), z unit-norm (B, d), labels (B,)."""
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = (z @ z.T / tau).masked_fill(eye, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    log_prob = log_prob.masked_fill(~pos, 0.0)
    n_pos = pos.sum(1)
    valid = n_pos > 0
    return -(log_prob.sum(1)[valid] / n_pos[valid]).mean()


def proxy_loss(z, target, proxies, tau):
    """Normalized-softmax proxy loss (Zhai & Wu 2019): cross-entropy over cos(z, proxy) / tau.

    z: (B, d) unit-norm embeddings; proxies: (C, d) the proxies competing in this softmax (all players, or
    only the players in the batch); target: (B,) index into proxies. Unlike SupCon there is no all-equal
    fixed point: the proxies are spread apart, so a constant embedding is never optimal.
    """
    return Fn.cross_entropy(z @ Fn.normalize(proxies, dim=1).T / tau, target)


def bundle_proxy_loss(z, target, proxies, tau):
    """Give equal weight to single routes and the normalized player means used for retrieval."""
    route_loss = proxy_loss(z, target, proxies, tau)
    # Pool exactly the players present, including when the softmax spans all proxies.
    present, inverse = torch.unique(target, sorted=True, return_inverse=True)
    sums = z.new_zeros(len(present), z.shape[1]).index_add(0, inverse, z)
    bundle_loss = proxy_loss(Fn.normalize(sums, dim=1), present, proxies, tau)
    return (route_loss + bundle_loss) / 2


def get_device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def save_checkpoint(path, model, stats, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "cfg": model.cfg,
                "stats": {k: np.asarray(v).tolist() for k, v in stats.items()}, "meta": meta}, path)


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ck["cfg"])
    if cfg.pop("arch", "transformer") == "ecapa":
        m = ECAPARouteNet(**cfg)
    else:
        m = RouteEncoder(**cfg)
    m.load_state_dict(ck["state"])
    m.to(device).eval()
    ck["stats"] = {k: np.asarray(v, np.float32) for k, v in ck["stats"].items()}
    return m, ck


def fit_whitening(embeddings, train_meta):
    """Estimate a regularized covariance on game training embeddings, weighting players equally."""
    if (not train_meta.source.eq("game").all() or not train_meta.split.eq("train").all()
            or len(train_meta) != len(embeddings)):
        raise ValueError("Whitening requires aligned game training rows only")
    z = np.asarray(embeddings, dtype=np.float64)
    counts = train_meta.groupby("nfl_id").nfl_id.transform("size").to_numpy()
    weights = 1.0 / counts
    weights /= weights.sum()
    mean = weights @ z
    x = z - mean
    cov = (x.T * weights) @ x
    variance = np.trace(cov) / z.shape[1]
    if not np.isfinite(variance) or variance <= 1e-12:
        raise ValueError("Cannot whiten collapsed or nonfinite embeddings")
    values, vectors = np.linalg.eigh(cov)
    scale = 1 / np.sqrt(0.9 * values + 0.1 * variance)
    matrix = (vectors * scale) @ vectors.T
    return {"embedding_mean": mean.astype(np.float32), "whitener": matrix.astype(np.float32)}


def whiten(embeddings, stats):
    """Apply the same frozen gallery transform to each route independently."""
    x = (embeddings - stats["embedding_mean"]) @ stats["whitener"]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 1e-12) or not np.isfinite(norms).all():
        raise ValueError("Invalid whitened embedding")
    return x / norms


@torch.no_grad()
def embed_routes(model, rs, rows, stats, device, bs=2048):
    """Embeddings for rs rows, averaging original + mirrored input (§5.1 step 6), renormalized."""
    model.eval()
    rows = np.asarray(rows)
    out = np.zeros((len(rows), model.cfg["emb_dim"]), np.float32)
    use_jerk = model.cfg.get("n_feat", C.N_FEAT) == C.N_FEAT_JERK
    caches = [rs.deterministic(False, jerk=use_jerk), rs.deterministic(True, jerk=use_jerk)] if use_jerk \
        else [rs.deterministic(False), rs.deterministic(True)]
    for s in range(0, len(rows), bs):
        r = rows[s:s + bs]
        z = 0
        for X, L in caches:
            Xs, M = D.standardize(X[r], L[r], stats)
            z = z + model(torch.from_numpy(Xs).to(device), torch.from_numpy(M).to(device))
        out[s:s + len(r)] = Fn.normalize(z, dim=-1).cpu().numpy()
    return whiten(out, stats) if "whitener" in stats else out
