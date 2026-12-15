"""Command-line entry point for the repoint research repository."""
import argparse
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
DATASETS = ("behave", "sloper4d", "m4human")
ABLATIONS = {
    "behave_random_permutation": "behave",
    "behave_sinkhorn_ot": "behave",
    "behave_fps_voronoi": "behave",
    "sloper4d_noise_001": "sloper4d",
    "m4human_lr_0008": "m4human",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Restore point clouds and evaluate human reconstruction.")
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "reproduce": "Set up a fresh checkout and rerun the reference benchmark from the transfer bundle.",
        "prepare": "Build paired training and evaluation caches from local dataset assets.",
        "export-geometry": "Export observations and full GT meshes before repoint sampling.",
        "sample-pairs": "Sample a prepared geometry dataset and match the endpoints for training.",
        "infer": "Restore one observed point cloud or a batch using a released Bridge.",
        "prepare-pretrain": "Generate synthetic multi-view data from decoded human bodies.",
        "pretrain": "Train a Bridge on the prepared synthetic pretraining cache.",
        "train": "Train the Bridge with the dataset recipe.",
        "regressor": "Train the dataset's body regressor from clean points.",
        "test": "Evaluate a Bridge and its paired regressor on the test split.",
        "visualize": "Plot a test sample using the saved input and restored points.",
        "refine": "Refit the body parameters to the restored test points.",
        "ablate": "Train an ablation with its recorded experiment settings.",
    }
    for name, description in descriptions.items():
        sub = commands.add_parser(name, help=description, description=description,
                                  epilog="Add --help after the dataset or recipe to see its options.")
        if name in ("prepare-pretrain", "pretrain"):
            sub.add_argument("selection", choices=("synthetic_300", "synthetic_1000"), metavar="RECIPE",
                             help="synthetic_300 | synthetic_1000")
        elif name == "ablate":
            sub.add_argument("selection", choices=ABLATIONS, metavar="RECIPE",
                             help=" | ".join(ABLATIONS))
        else:
            sub.add_argument("selection", choices=DATASETS, metavar="DATASET",
                             help=" | ".join(DATASETS))
        sub.add_argument("options", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)

    # This cache transform has named options and no dataset selector.
    commands.add_parser("prepare-matching", help="Build a BEHAVE target-matching ablation cache.",
                        add_help=False)
    args, remaining = parser.parse_known_args(argv)
    if args.command == "prepare-matching":
        execute("scripts.prepare.matching", remaining)
    if remaining:
        parser.error("unrecognized arguments: " + " ".join(remaining))
    name, selection = args.command, args.selection
    dataset = ABLATIONS[selection] if name == "ablate" else selection
    config = ROOT / "configs" / dataset
    cache = ROOT / "data" / dataset / "clean"
    weights = ROOT / "checkpoints" / dataset
    runs = ROOT / "runs" / dataset
    options = []
    if name == "reproduce":
        module = "scripts.reproduce"
        options = ["--dataset", dataset]
    elif name == "prepare":
        module = f"scripts.prepare.{dataset}"
        options = ["--output", ROOT / "data" / dataset]
    elif name in ("export-geometry", "sample-pairs"):
        geometry = ROOT / "data" / dataset / "geometry"
        if name == "export-geometry":
            module = "scripts.prepare.geometry_export"
            options = ["--dataset", dataset, "--output", geometry]
        else:
            module = "scripts.prepare.geometry_pairs"
            options = ["--dataset", dataset, "--input", geometry, "--output", ROOT / "data" / dataset / "bridge"]
    elif name == "infer":
        module = "repoint.inference.bridge"
        options = ["--checkpoint", weights / "bridge.pt"]
    elif name == "prepare-pretrain":
        module = "scripts.prepare.pretrain"
        options = ["--recipe", selection, "--output", ROOT / "data" / "pretrain" / selection]
    elif name == "pretrain":
        module = "repoint.training.bridge"
        options = ["--config", ROOT / "configs" / "pretrain" / (selection + ".json"),
                   "--output-dir", ROOT / "runs" / "pretrain" / selection]
    elif name in ("train", "ablate"):
        module = "repoint.training.bridge"
        file = config / "bridge.json" if name == "train" else ROOT / "configs" / "ablations" / (selection + ".json")
        output = runs / "train" if name == "train" else runs / "ablations" / selection
        options = ["--config", file, "--output-dir", output]
    elif name == "regressor":
        module = "repoint.training.body_regressor"
        options = ["--config", config / "regressor.json", "--output-dir", runs / "regressor"]
    elif name == "test":
        module = "repoint.evaluation.behave" if dataset == "behave" else "repoint.evaluation.native"
        options = ["--cache-dir", cache, "--repoint-checkpoint", weights / "bridge.pt",
                   "--regressor-checkpoint", weights / "regressor.pt", "--output-dir", runs / "test"]
    elif name == "visualize":
        module = "scripts.visualize"
        options = ["--prediction", runs / "test" / "original_50" / "predicted_points.npy",
                   "--up-axis", "z" if dataset == "m4human" else "y", "--output", runs / "points.png"]
    elif name == "refine":
        module = "repoint.evaluation.refine"
        options = ["--dataset", dataset, "--cache-dir", cache, "--evaluation-dir", runs / "test",
                   "--output-dir", runs / "refine"]
    execute(module, [*options, *args.options])


def execute(module, options):
    # Replace the launcher so signals and torchrun's per-rank environment reach the worker.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    os.execve(sys.executable, [sys.executable, "-m", module, *map(str, options)], env)


if __name__ == "__main__":
    main()
