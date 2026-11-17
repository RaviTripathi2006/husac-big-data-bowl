"""Route encoder (§5.2), SupCon loss (§5.3), checkpoint I/O, and embedding with mirror TTA."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from . import config as C
from . import data as D


class RouteEncoder(nn.Module):
    """Per-frame tokens + [CLS] -> pre-LN transformer -> 64-d unit-norm route fingerprint."""

    def __init__(self, n_feat=C.N_FEAT, d_model=C.D_MODEL, n_layers=C.N_LAYERS, n_heads=C.N_HEADS,
                 d_ff=C.D_FF, dropout=C.DROPOUT, emb_dim=C.EMB_DIM, max_len=C.WINDOW):
        super().__init__()
        self.cfg = dict(n_feat=n_feat, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff,
                        dropout=dropout, emb_dim=emb_dim, max_len=max_len)
        self.inp = nn.Linear(n_feat, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, max_len + 1, d_model))  # learned: windows are onset-aligned
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, emb_dim))

    def forward(self, x, mask):
        """x: (B, T, n_feat) standardized; mask: (B, T) True = real frame."""
        B, T, _ = x.shape
        h = torch.cat([self.cls.expand(B, -1, -1), self.inp(x)], dim=1) + self.pos[:, :T + 1]
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), ~mask], dim=1)
        h = self.encoder(h, src_key_padding_mask=pad)
        return Fn.normalize(self.head(self.norm(h[:, 0])), dim=-1)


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


def get_device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def save_checkpoint(path, model, stats, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "cfg": model.cfg,
                "stats": {k: np.asarray(v).tolist() for k, v in stats.items()}, "meta": meta}, path)


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = RouteEncoder(**ck["cfg"])
    m.load_state_dict(ck["state"])
    m.to(device).eval()
    ck["stats"] = {k: np.asarray(v, np.float32) for k, v in ck["stats"].items()}
    return m, ck


@torch.no_grad()
def embed_routes(model, rs, rows, stats, device, bs=2048):
    """Embeddings for rs rows, averaging original + mirrored input (§5.1 step 6), renormalized."""
    model.eval()
    rows = np.asarray(rows)
    out = np.zeros((len(rows), model.cfg["emb_dim"]), np.float32)
    caches = [rs.deterministic(False), rs.deterministic(True)]
    for s in range(0, len(rows), bs):
        r = rows[s:s + bs]
        z = 0
        for X, L in caches:
            Xs, M = D.standardize(X[r], L[r], stats)
            z = z + model(torch.from_numpy(Xs).to(device), torch.from_numpy(M).to(device))
        out[s:s + len(r)] = Fn.normalize(z, dim=-1).cpu().numpy()
    return out
