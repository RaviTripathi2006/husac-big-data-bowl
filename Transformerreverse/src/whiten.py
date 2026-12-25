"""Fit a frozen embedding transform on a development checkpoint's game training routes."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import config as C
from . import data as D
from . import validation
from .model import embed_routes, fit_whitening, get_device, load_checkpoint, save_checkpoint
from .utils import log_run, sha256_file


def run(checkpoint, *, allow_final=False):
    checkpoint = Path(checkpoint)
    tag = f"whitened_{checkpoint.stem}"
    output = C.MODELS / f"{tag}.pt"
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Checkpoint already exists: {output}")

    source_hash = sha256_file(checkpoint)
    device = get_device()
    model, source = load_checkpoint(checkpoint, device)
    if sha256_file(checkpoint) != source_hash:
        raise ValueError("Source checkpoint changed while being loaded")
    if {"embedding_mean", "whitener"} & source["stats"].keys():
        raise ValueError("Checkpoint already contains whitening statistics")
    is_final = bool(source["meta"].get("final", "selection" not in source["meta"] and "epoch" in source["meta"]))
    if allow_final:
        if not is_final:
            raise ValueError("--final requires a full-data final checkpoint (meta.final=True)")
        routes = D.load_game_population_set()
        train = routes
        fit_meta = train.meta.assign(split="train")
    else:
        routes = validation.development_routes(source)
        train_rows = np.flatnonzero(routes.meta["split"].to_numpy() == "train")
        if not train_rows.size:
            raise ValueError("No game training routes available for whitening")
        train = routes.subset(train_rows)
        fit_meta = train.meta
    if not train.meta["source"].eq("game").all():
        raise ValueError("Whitening requires game training routes")

    embeddings = embed_routes(model, train, np.arange(len(train)), source["stats"], device)
    stats = {**source["stats"], **fit_whitening(embeddings, fit_meta)}
    meta = {
        "tag": tag,
        "final": is_final,
        "strict_games": bool(source["meta"].get("strict_games", False)),
        "source_checkpoint": checkpoint.name,
        "source_checkpoint_sha256": source_hash,
        "source_metadata": source["meta"],
        "whitening_train_routes": len(train),
    }
    C.MODELS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=C.MODELS) as temp_dir:
        staged = Path(temp_dir) / output.name
        save_checkpoint(staged, model, stats, meta)
        # Publish only a complete checkpoint and fail if another process claimed the name.
        os.link(staged, output)
    log_run("whiten", f"{tag} source={checkpoint.name} sha256={source_hash} "
            f"final={is_final} strict_games={meta['strict_games']} train_routes={len(train)}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--final", action="store_true",
                        help="Fit whitening on 100% of game routes for a final full-data checkpoint")
    args = parser.parse_args(argv)
    print(run(args.checkpoint, allow_final=args.final))


if __name__ == "__main__":
    main()
