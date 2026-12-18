"""
scripts/promote_production.py
==============================
Promote a trained model checkpoint to the production manifest.

Usage:
  python scripts/promote_production.py --model mf --split a --version 1.0.0

This writes artifacts/dev/production_manifest.json which is loaded by
the backend at startup. Run this once after training completes and you
have verified the checkpoint.

§9.F compliance:
  - Only explicitly promoted checkpoints are used for inference.
  - The manifest records source experiment, split, and version.
  - The backend NEVER auto-discovers checkpoints by recency.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ART_DIR   = REPO_ROOT / "artifacts" / "dev"
SPLITS_META = REPO_ROOT / "data" / "splits" / "split_metadata.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Promote a trained checkpoint to the production manifest."
    )
    parser.add_argument("--model", choices=["mf", "ncf"], required=True,
                        help="Model type to promote.")
    parser.add_argument("--split", choices=["a", "b"], default="a",
                        help="Which split's checkpoint to use (default: a).")
    parser.add_argument("--version", default="1.0.0",
                        help="Human-readable version string (default: 1.0.0).")
    args = parser.parse_args()

    model_dir = ART_DIR / args.model
    ckpt_name = f"{args.model}_split_{args.split}.pt"
    ckpt_path = model_dir / ckpt_name

    if not ckpt_path.exists():
        print(f"ERROR: Checkpoint not found: {ckpt_path}")
        print("Run scripts/run_experiment.py first.")
        sys.exit(1)

    # Look for item map saved alongside checkpoint
    item_map_path = model_dir / f"item_map_split_{args.split}.json"
    if not item_map_path.exists():
        # Older format: single item_map.json
        item_map_path = model_dir / "item_map.json"
    if not item_map_path.exists():
        print(f"ERROR: Item map not found in {model_dir}")
        print("Re-run scripts/run_experiment.py — it now saves item maps automatically.")
        sys.exit(1)

    # Read config from results.json if available
    config: dict = {}
    results_path = ART_DIR / "results.json"
    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)
        model_key = args.model.upper() if args.model != "ncf" else "NeuMF"
        cfg = results.get("models", {}).get(model_key, {}).get("config", {})
        config = cfg

    # Gather split metadata
    split_note = f"Split {'A' if args.split == 'a' else 'B'}"
    if SPLITS_META.exists():
        with open(SPLITS_META) as f:
            meta = json.load(f)
        split_note = json.dumps(meta.get(f"split_{'a' if args.split == 'a' else 'b'}", {}))

    fingerprint = sha256_of(ckpt_path)

    manifest = {
        "version": args.version,
        "model_type": args.model,
        "checkpoint": str(ckpt_path),
        "item_map": str(item_map_path),
        "split": args.split.upper(),
        "config": config,
        "checkpoint_sha256": fingerprint,
        "n_users": config.get("n_users", 1000),  # placeholder; updated by training script
        "source_experiment": f"{args.model}_split_{args.split}",
        "promoted_note": (
            f"Promoted model: {args.model.upper()} v{args.version}, "
            f"split {args.split.upper()}. "
            f"Checkpoint SHA-256: {fingerprint[:16]}…"
        ),
    }

    out_path = ART_DIR / "production_manifest.json"
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Production manifest written to: {out_path}")
    print(f"  model_type : {args.model}")
    print(f"  checkpoint : {ckpt_path.name}")
    print(f"  version    : {args.version}")
    print(f"  sha256     : {fingerprint[:32]}…")
    print()
    print("Restart the backend to load the new production model:")
    print("  cd backend && uvicorn app.main:app --reload --port 8000")


if __name__ == "__main__":
    main()

