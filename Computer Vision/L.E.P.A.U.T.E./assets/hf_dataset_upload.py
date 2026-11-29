"""Upload the L.E.P.A.U.T.E. image-folder dataset to the Hugging Face Hub.

The dataset directory must follow the ``imagefolder`` layout, i.e.::

    <dataset-dir>/<split>/<class>/*.jpg

Configure the source directory either with ``--dataset-dir`` or with the
``LEPAUTE_DATASET_DIR`` environment variable.  Example::

    LEPAUTE_DATASET_DIR=./dataset/lepaute_train_dataset \\
        python assets/hf_dataset_upload.py --repo-id dev1virtuoso/lepaute-dataset
"""

from __future__ import annotations

import argparse
import os

from datasets import load_dataset

DEFAULT_REPO_ID = "dev1virtuoso/lepaute-dataset"
DEFAULT_DATASET_DIR = os.environ.get(
    "LEPAUTE_DATASET_DIR",
    os.path.join("dataset", "lepaute_train_dataset"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload an imagefolder dataset to the Hugging Face Hub."
    )
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_DATASET_DIR,
        help="Local imagefolder dataset directory "
        "(default: $LEPAUTE_DATASET_DIR or ./dataset/lepaute_train_dataset).",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help="Hugging Face Hub repository id (default: %(default)s).",
    )
    parser.add_argument(
        "--max-shard-size",
        default="3GB",
        help="Maximum shard size passed to push_to_hub (default: %(default)s).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create/update a private dataset repository.",
    )
    parser.add_argument(
        "--commit-message",
        default="Upload L.E.P.A.U.T.E. dataset frames",
        help="Commit message used for the Hub upload.",
    )
    parser.add_argument(
        "--num-proc",
        type=int,
        default=1,
        help="Number of worker processes used while writing shards (default: 1).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if not os.path.isdir(args.dataset_dir):
        raise SystemExit(f"Dataset directory not found: {args.dataset_dir}")

    print(f"Initialising the imagefolder loader from: {args.dataset_dir}")
    dataset = load_dataset("imagefolder", data_dir=args.dataset_dir, split=None)

    print("\nDataset loaded. Structure:")
    print(dataset)
    for split_name in dataset.keys():
        print(f"  {split_name}: {len(dataset[split_name])} samples")

    print(f"\nUploading to the Hugging Face Hub repository '{args.repo_id}'")
    print("(this can take a while for large datasets)...")
    dataset.push_to_hub(
        repo_id=args.repo_id,
        max_shard_size=args.max_shard_size,
        private=args.private,
        commit_message=args.commit_message,
        num_proc=args.num_proc,
    )
    print("Upload complete.")


if __name__ == "__main__":
    main()
