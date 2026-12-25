"""Train the route encoder on GAME routes only (§5.3, §6).

Tuning run:  python -m src.train --layers 4 --tau 0.1 --lr 3e-4 --seed 0
Final fit:   python -m src.train --final --stop-epoch 23 --layers 4 --tau 0.1 --lr 3e-4 --seed 0
(Use src.tune to run the whole grid / selection / 5 final seeds.)
"""
import argparse
import math
import time

import numpy as np
import torch

from . import config as C
from . import data as D
from .model import ECAPARouteNet, RouteEncoder, bundle_proxy_loss, get_device, proxy_loss, save_checkpoint, supcon_loss
from .utils import log_run, now, write_json
from .validation import game_val_metrics


def init_optimizer(model, n_players, lr, steps, warm, loss="proxy"):
    groups = [{"params": list(model.parameters()), "lr": lr}]
    proxies = None
    if loss == "proxy":
        device = next(model.parameters()).device
        proxies = torch.nn.Parameter(torch.randn(n_players, model.cfg["emb_dim"], device=device))
        groups.append({"params": [proxies], "lr": lr * C.PROXY_LR_MULT, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    return opt, sched, proxies


def train_step(model, optimizer, rs, stats, ids, idx, lab, rng, *, tau=C.TAU, scope=C.PROXY_SCOPE,
               augment=True, bundles=False):
    """One shared optimizer update for the short pilot and full training."""
    opt, sched, proxies = optimizer
    device = next(model.parameters()).device
    X, L = D.stack_examples([rs.example(i, rng=rng, augment=augment) for i in idx])
    Xs, Mk = D.standardize(X, L, stats)
    z = model(torch.from_numpy(Xs).to(device), torch.from_numpy(Mk).to(device))
    if proxies is None:
        batch_loss = supcon_loss(z, torch.as_tensor(lab, device=device), tau)
    else:
        li = np.searchsorted(ids, lab)
        cls, target = np.unique(li, return_inverse=True) if scope == "batch" else (np.arange(len(ids)), li)
        objective = bundle_proxy_loss if bundles else proxy_loss
        batch_loss = objective(z, torch.as_tensor(target, device=device),
                               proxies[torch.as_tensor(cls, device=device)], tau)
    opt.zero_grad()
    batch_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
    opt.step()
    sched.step()
    return batch_loss.item()


def run(layers=C.N_LAYERS, tau=C.TAU, lr=C.LR, seed=0, final=False, stop_epoch=None, tag=None,
        max_epochs=C.MAX_EPOCHS, loss=C.LOSS, scope=C.PROXY_SCOPE, augment=True,
        temporal=False, balanced=False, bundles=False, strict_games=False, arch=C.ARCH):
    if arch == "ecapa":
        default_tag = f"{C.FINAL_MODEL_PREFIX}{seed}" if final else f"ecapa_recognizer_s{seed}"
    else:
        default_tag = f"final_seed{seed}" if final else f"tune_L{layers}_tau{tau}_lr{lr}_s{seed}"
    tag = tag or default_tag
    options = dict(temporal=temporal, balanced=balanced, bundles=bundles, strict_games=strict_games)
    if any(options.values()):
        # Keep candidate weights and run logs outside the default grid and final model names.
        tag = "_".join([key for key, enabled in options.items() if enabled] + [tag])
        if (C.MODELS / f"{tag}.pt").exists() or (C.RUNS / f"{tag}.json").exists():
            raise FileExistsError(f"Experiment {tag} exists. Choose a fresh --tag.")
    if final and not stop_epoch:
        raise ValueError("--final needs --stop-epoch (from src.tune select)")
    if final and strict_games:
        raise ValueError("--strict-games applies to development fits only")
    if bundles and loss != "proxy":
        raise ValueError("--bundles requires the proxy loss")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = get_device()
    players = D.load_players()
    rs = D.load_game_population_set()
    if strict_games:
        rs = D.disjoint_games(rs)
    if arch == "ecapa":
        rs = D.RouteSet(rs.meta, rs.xy, jerk=True)
    rows = np.arange(len(rs)) if final else np.flatnonzero(rs.meta["split"].to_numpy() == "train")
    stats = D.compute_stats(rs, rows)
    if arch == "ecapa":
        sampler = D.PosStratifiedPKSampler(rs.meta, rows, rng, balanced=True)
        model = ECAPARouteNet(n_feat=C.N_FEAT_JERK, channels=C.ECAPA_CHANNELS).to(device)
    else:
        sampler = D.PKSampler(rs.meta, rows, rng, balanced=balanced)
        model = RouteEncoder(n_layers=layers, temporal=temporal).to(device)
    ids = np.sort(rs.meta["nfl_id"].iloc[rows].unique())  # one proxy per training identity

    optimizer = init_optimizer(model, len(ids), lr, max_epochs * len(sampler), C.WARMUP_EPOCHS * len(sampler), loss)
    provenance = {"tag": tag, "arch": arch, "final": final, "seed": seed, "loss": loss, "scope": scope, **options}
    n_epochs = stop_epoch if final else max_epochs  # final fit replays the tuning schedule, stopped at the chosen epoch

    batch = C.P_PLAYERS * 2 * C.K_PER_TYPE
    chance = (math.log(batch - 1) if loss == "supcon" else
              math.log(C.P_PLAYERS) if scope == "batch" else math.log(len(ids)))
    print(f"[{tag}] loss={loss}{'/' + scope if loss == 'proxy' else ''} device={device} identities={len(ids)} "
          f"train_routes={len(rows)} batches/epoch={len(sampler)} params={sum(p.numel() for p in model.parameters()):,} "
          f"know-nothing loss={chance:.3f}")
    history, best, best_epoch, t0 = [], -np.inf, 0, time.time()
    for ep in range(1, n_epochs + 1):
        model.train()
        losses = []
        for idx, lab in sampler:
            losses.append(train_step(model, optimizer, rs, stats, ids, idx, lab, rng,
                                     tau=tau, scope=scope, augment=augment, bundles=bundles))
        rec = {"epoch": ep, "loss": float(np.mean(losses)), "minutes": round((time.time() - t0) / 60, 1)}
        if not final:
            rec.update(game_val_metrics(model, rs, stats, device, players))
            if rec["selection"] > best:
                best, best_epoch = rec["selection"], ep
                save_checkpoint(C.MODELS / f"{tag}.pt", model, stats, {**provenance, **rec})
        history.append(rec)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
        if not final and ep - best_epoch >= C.PATIENCE:
            break
    if final:
        save_checkpoint(C.MODELS / f"{tag}.pt", model, stats, {**provenance, "epoch": n_epochs})

    out = {**provenance, "when": now(), "layers": layers, "tau": tau, "lr": lr,
           "augment": augment, "know_nothing_loss": chance,
           "stop_epoch": stop_epoch, "best_epoch": best_epoch, "best_selection": best, "history": history}
    best_rec = next((h for h in history if h["epoch"] == best_epoch), {})
    write_json(C.RUNS / f"{tag}.json", out)
    log_run("train", f"{tag} [{loss}{'/' + scope if loss == 'proxy' else ''}{'' if augment else ', no-aug'}]: " +
            (f"epochs={n_epochs}" if final else
             f"best_epoch={best_epoch} within={best_rec.get('within_auc', float('nan')):.3f} "
             f"teammate={best_rec.get('teammate_auc', float('nan')):.3f} "
             f"emb_cos={best_rec.get('emb_mean_cos', float('nan')):.3f} "
             f"loss={best_rec.get('loss', float('nan')):.3f}/chance {chance:.3f}"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=C.N_LAYERS)
    ap.add_argument("--tau", type=float, default=C.TAU)
    ap.add_argument("--lr", type=float, default=C.LR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--stop-epoch", type=int)
    ap.add_argument("--tag")
    ap.add_argument("--loss", default=C.LOSS, choices=["proxy", "supcon"])
    ap.add_argument("--scope", default=C.PROXY_SCOPE, choices=["batch", "all"])
    ap.add_argument("--arch", default=C.ARCH, choices=["ecapa", "transformer"])
    ap.add_argument("--max-epochs", type=int, default=C.MAX_EPOCHS)
    ap.add_argument("--temporal", action="store_true", help="Local temporal filters and distribution pooling")
    ap.add_argument("--balanced", action="store_true", help="Balance player exposure and diversify games")
    ap.add_argument("--bundles", action="store_true", help="Average route and player-mean proxy losses")
    ap.add_argument("--strict-games", action="store_true", help="Purge every validation game from training")
    a = ap.parse_args(argv)
    run(a.layers, a.tau, a.lr, a.seed, a.final, a.stop_epoch, a.tag, max_epochs=a.max_epochs,
        loss=a.loss, scope=a.scope, temporal=a.temporal, balanced=a.balanced, bundles=a.bundles,
        strict_games=a.strict_games, arch=a.arch)


if __name__ == "__main__":
    main()
