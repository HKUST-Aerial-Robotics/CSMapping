import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m csmapping")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--condition", choices=("sd", "none"), required=True)
    common.add_argument("--data-root", type=Path, required=True, help="Canonical processed dataset")
    common.add_argument("--vae-checkpoint", type=Path, help="Trained MapVAE checkpoint")
    common.add_argument("--output-dir", type=Path, required=True)

    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", parents=[common])
    training.add_argument("--stage", choices=("vae", "dit"), default="dit")
    training.add_argument("--gpus", type=int, default=1, help="Local GPUs; use 0 for a CPU smoke test")
    training.add_argument("--global-batch-size", type=int, help="Default: VAE 256, DiT 192")
    training.add_argument("--max-steps", type=int, help="Default: VAE 50000, DiT 200000")
    training.add_argument("--num-workers", "--workers", type=int, default=8)
    training.add_argument("--resume", type=Path, help="Resume model, optimizer and step from a Lightning checkpoint")
    training.add_argument("--bootstrap-vae", type=Path, help="Local diffusers Stable Diffusion VAE directory")
    training.add_argument("--limit-train-samples", type=int, help="Select the first N training patches for smoke tests")
    training.add_argument("--limit-val-samples", type=int, help="Select the first N validation patches for smoke tests")

    evaluation = commands.add_parser("evaluate", parents=[common])
    evaluation.add_argument("--dit-checkpoint", type=Path, required=True)
    evaluation.add_argument(
        "--raw-nuscenes-root", type=Path, help="Recompute SD conditions for regions missing from the canonical cache",
    )
    evaluation.add_argument("--basis", type=Path, help="Cached 4096-dimensional Gaussian basis")
    evaluation.add_argument("--initializer-source", default="historical", help="Name of a canonical initializer collection")
    evaluation.add_argument("--region-id", action="append", help="Evaluate these region IDs; default is all regions")
    evaluation.add_argument("--shard-id", type=int, default=0)
    evaluation.add_argument("--total-shards", type=int, default=1)
    evaluation.add_argument("--batch-size", type=int, default=1, help="Regions optimized together on each device")
    evaluation.add_argument("--threshold", type=float, default=0.5, help="Final decoder foreground threshold")
    evaluation.add_argument("--num-iterations", type=int, default=60)
    evaluation.add_argument(
        "--snapshot-step", action="append", type=int, default=[],
        help="Also export the map after this many optimizer updates. Repeat to record multiple steps.",
    )
    evaluation.add_argument("--device", default="cuda")

    args = parser.parse_args(argv)
    if args.command == "train":
        from .train import train

        train(args)
    else:
        from .evaluate import evaluate

        evaluate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
