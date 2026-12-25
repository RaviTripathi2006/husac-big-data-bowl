"""Identification metrics, permutation test, bootstrap, decision rule (idea.md §7–§8)."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import config as C


def column_center(S):
    """Hubness correction: subtract each candidate's mean similarity over the probes (label-free)."""
    return S - S.mean(axis=0, keepdims=True)


def z_score_matrix(S):
    """Standardize a score matrix to zero mean and unit SD for scale-free ensemble blending."""
    S = np.asarray(S, dtype=np.float64)
    return (S - S.mean()) / (S.std() + 1e-9)


def top_k_similarity(probe_embs, gallery_embs, k=C.GALLERY_TOP_K):
    """Set-to-set score: mean over probe routes of the top-k closest routes in the candidate gallery."""
    sim = np.asarray(probe_embs, dtype=np.float64) @ np.asarray(gallery_embs, dtype=np.float64).T
    kk = min(int(k), sim.shape[1])
    return float(np.partition(sim, -kk, axis=1)[:, -kk:].mean())


def sinkhorn(S, tau=C.SINKHORN_TAU, iters=C.SINKHORN_ITERS):
    """Entropic optimal-transport calibration: doubly-stochastic log-matrix (permutation-equivariant)."""
    Z = z_score_matrix(S)
    A = Z / float(tau)
    P = np.exp(A - A.max(axis=1, keepdims=True))
    for _ in range(int(iters)):
        P /= P.sum(axis=1, keepdims=True) + 1e-12
        P /= P.sum(axis=0, keepdims=True) + 1e-12
    return np.log(P + 1e-12)


def rank_matrix(S):
    """R[i, c] = normalized rank of candidate c in probe row i: 0 = best, 1 = worst, ties count half."""
    S = np.asarray(S, dtype=np.float64)
    n = S.shape[1]
    cmp_gt = S[:, None, :] > S[:, :, None]   # [i, c, j] = S[i, j] > S[i, c]
    cmp_eq = S[:, None, :] == S[:, :, None]
    return (cmp_gt.sum(-1) + 0.5 * (cmp_eq.sum(-1) - 1)) / (n - 1)


def truth_ranks(S, truth):
    R = rank_matrix(S)
    return R[np.arange(len(truth)), np.asarray(truth)]


def pooled_auc(blocks):
    """blocks: square score matrices with the true match on the diagonal. AUC = 1 - mean normalized rank."""
    r = np.concatenate([np.diag(rank_matrix(S)) for S in blocks])
    return 1.0 - r.mean(), r


def permutation_test(blocks, n_perm=C.N_PERM, seed=C.TEST_SEED):
    """Within-block permutations of the probe <-> candidate correspondence. One-sided p for AUC > 0.5."""
    rng = np.random.default_rng(seed)
    Rs = [rank_matrix(S) for S in blocks]
    N = sum(len(R) for R in Rs)
    obs = 1.0 - np.concatenate([np.diag(R) for R in Rs]).mean()
    null = np.empty(n_perm)
    for k in range(n_perm):
        tot = 0.0
        for R in Rs:
            n = len(R)
            tot += R[np.arange(n), rng.permutation(n)].sum()
        null[k] = 1.0 - tot / N
    p = (1 + np.sum(null >= obs)) / (n_perm + 1)
    return float(obs), float(p), null


def bootstrap(blocks, n_boot=C.N_BOOT, seed=C.TEST_SEED + 1):
    """Resample probe players within block (gallery and centering fixed)."""
    rng = np.random.default_rng(seed)
    diags = [np.diag(rank_matrix(S)) for S in blocks]
    boot = np.empty(n_boot)
    for k in range(n_boot):
        boot[k] = 1.0 - np.concatenate([d[rng.integers(0, len(d), len(d))] for d in diags]).mean()
    return {"ci95": (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))),
            "upper95_one_sided": float(np.quantile(boot, 0.95)), "sd": float(boot.std())}


def retrieval_stats(blocks):
    ranks, chance, hung = [], [], []
    for S in blocks:
        n = len(S)
        d = np.diag(S)
        gt = (S > d[:, None]).sum(1)
        eq = (S == d[:, None]).sum(1) - 1
        ranks.append(1 + gt + 0.5 * eq)
        chance.append(np.full(n, 1.0 / n))
        r, c = linear_sum_assignment(-S)
        hung.append(c[np.argsort(r)] == np.arange(n))
    ranks, chance, hung = np.concatenate(ranks), np.concatenate(chance), np.concatenate(hung)
    return {"top1": float(np.mean(ranks <= 1)), "top5": float(np.mean(ranks <= 5)),
            "mrr": float(np.mean(1.0 / ranks)), "hungarian_acc": float(hung.mean()),
            "chance_top1": float(chance.mean())}


def decision(auc, p, upper95=None, gates_passed=None):
    """Plain one-sided test against the null (AUC = 0.5) at ALPHA. No equivalence bound (user decision 2026-11-14)."""
    if p < C.ALPHA:
        return "SIGNAL: combine route tracking carries player-specific movement signal recoverable from game routes"
    return "NO DETECTABLE SIGNAL: cannot reject the null (report the AUC and its confidence interval)"
