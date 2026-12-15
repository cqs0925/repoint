"""Reproduce the released checkpoint benchmark from the private transfer bundle."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile
import zlib

from scripts.checkpoint_files import parent_members


ROOT = Path(__file__).resolve().parents[1]
BODY_DIR = {"behave": "smplh", "sloper4d": "smpl", "m4human": "smplx"}
PARENT_POINTS = {"behave": 1000, "sloper4d": 300}
CHUNK = 4 * 1024 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def install_geometry(archive, destination):
    # ZIP members are data files under the split or root, relative to geometry/.
    with zipfile.ZipFile(archive) as source, ExitStack() as stack:
        new = not destination.exists()
        if new:
            temporary = stack.enter_context(tempfile.TemporaryDirectory(dir=destination.parent))
            root = Path(temporary) / "geometry"
            root.mkdir()
        else:
            root = destination
        for member in source.infolist():
            name = Path(member.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Invalid geometry archive path {name}")
            if member.is_dir():
                continue
            target = root / name
            if new:
                target.parent.mkdir(exist_ok=True, parents=True)
                with source.open(member) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
            else:
                if target.stat().st_size != member.file_size:
                    raise ValueError(f"Different geometry file at {target}")
                crc = 0
                with target.open("rb") as f:
                    for block in iter(lambda: f.read(CHUNK), b""):
                        crc = zlib.crc32(block, crc)
                if crc != member.CRC:
                    raise ValueError(f"Geometry checksum mismatch at {target}")
        if new:
            root.rename(destination)


def install_weights(archive, dataset):
    wanted = [f"checkpoints/{dataset}/{file}.pt" for file in ("bridge", "regressor")]
    with zipfile.ZipFile(archive) as source:
        manifest = json.loads(source.read("checkpoints/MANIFEST.json"))
        files = {item["path"]: item for item in manifest["files"]}
        members = {name: name for name in wanted}
        if dataset in PARENT_POINTS:
            count = PARENT_POINTS[dataset]
            parents = parent_members(manifest, count)
            if len(parents) != 1:
                raise ValueError(f"Expected one {count}-point training initialization in {archive}")
            members[f"checkpoints/pretrain/synthetic_{count}.pt"] = parents.pop()
        for destination, name in members.items():
            target = ROOT / destination
            expected = files[name]["sha256"]
            if target.exists():
                if sha256(target) != expected:
                    raise ValueError(f"A different checkpoint is already installed at {target}")
                continue
            target.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                staged = Path(temp) / target.name
                with source.open(name) as src, staged.open("xb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
                if sha256(staged) != expected:
                    raise ValueError(f"Checkpoint checksum mismatch for {name}")
                staged.rename(target)
        return manifest["archived_full_tests"][dataset]


def invoke(*args):
    command = [sys.executable, *map(str, args)]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def prepare(dataset, bundle, training, workers):
    home = ROOT / "data" / dataset
    home.mkdir(exist_ok=True, parents=True)
    geometry_zip = bundle / "stage1" / f"repoint-stage1-{dataset}.zip"
    labels = bundle / "labels" / f"repoint-labels-{dataset}.zip"
    weights = bundle / "weights/repoint-weights.zip"
    if not weights.exists():
        archives = list(weights.parent.glob("*-weights.zip"))
        if len(archives) == 1:
            weights = archives[0]
    models = bundle / "assets" / BODY_DIR[dataset]
    projection = bundle / "assets/transfer/smplx_to_smpl_numeric.npz"
    for path in (geometry_zip, labels, weights, models):
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. See docs/reproduce.md for the transfer layout.")
    geometry = home / "geometry"
    clean = home / ("clean" if training else "benchmark-test")
    with (home / ".reproduction.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        install_geometry(geometry_zip, geometry)
        reference = install_weights(weights, dataset)
        signature = {"labels_sha256": sha256(labels),
                     "geometry_metadata_sha256": sha256(geometry / "metadata.json"),
                     "body_model_root": str(models), "geometry_directory": str(geometry)}
        receipt = home / f".{clean.name}-reproduction-inputs.json"
        if not clean.exists():
            options = ["--projection", projection] if dataset == "m4human" else []
            if not training:
                options += ["--splits", "test"]
            receipt.write_text(json.dumps(signature, indent=2) + "\n")
            invoke("-m", "scripts.prepare.benchmark", "prepare", "--geometry", geometry,
                   "--labels", labels, "--output", clean, "--body-model-root", models, "--workers", workers, *options)
        elif not receipt.is_file() or json.loads(receipt.read_text()) != signature:
            raise ValueError(f"{clean} already exists with different or unknown inputs. "
                             "Use a fresh checkout for the reference workflow.")
        if training:
            bridge = home / "bridge"
            pair_receipt = home / ".bridge-reproduction-inputs.json"
            if not bridge.exists():
                pair_receipt.write_text(json.dumps(signature, indent=2) + "\n")
                invoke("run.py", "sample-pairs", dataset, "--neutral-smpl",
                       bundle / "assets/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl", "--workers", workers)
            elif not pair_receipt.is_file() or json.loads(pair_receipt.read_text()) != signature:
                raise ValueError(f"An unrelated training cache exists at {bridge}; use a fresh checkout.")
    return reference, clean


def report(raw_dir, fit_dir, reference, expected_count):
    raw = json.loads((raw_dir / "summary.json").read_text())
    fitted = json.loads((fit_dir / "summary.json").read_text())
    full = expected_count == reference["samples"]
    for summary in (raw, fitted):
        if (summary["status"] != "complete" or summary["samples"] != expected_count
                or summary["full_test"] != full):
            raise ValueError("Incomplete evaluation or unexpected split coverage")
    raw_metrics = raw["conditions"]["original_50"]["mean"]
    print(f"{expected_count}/{reference['samples']} test records", flush=True)
    for stage, actual, key in (("before", raw_metrics, "before_refinement_mm"),
                               ("after", fitted["after"], "after_refinement_mm")):
        for metric, value in reference[key].items():
            measured = actual[metric]
            if not math.isfinite(measured):
                raise ValueError(f"Non-finite {stage} {metric}")
            comparison = f" (reference {value:.4f}, delta {measured-value:+.4f})" if full else ""
            print(f"  {stage} {metric}: {measured:.4f}{comparison}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=BODY_DIR)
    parser.add_argument("--bundle", required=True, type=Path, help="Directory containing stage1/, labels/, assets/ and weights/")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-training", action="store_true", help="Prepare all splits for Bridge and regressor training, including matching")
    parser.add_argument("--workers", type=int, default=min(4, len(os.sched_getaffinity(0))), help="CPU workers for geometry preprocessing")
    mode.add_argument("--prepare-only", action="store_true", help="Install data and checkpoints; skip evaluation")
    parser.add_argument("--max-samples", type=int, help="Evaluate only a prefix as a smoke test")
    args = parser.parse_args(argv)
    bundle = args.bundle.expanduser().resolve()
    prior = bundle / "assets/gmm_08.pkl"
    prepare_only = args.prepare_only or args.prepare_training
    if args.workers < 1:
        parser.error("--workers must be positive")
    if prepare_only and args.max_samples is not None:
        parser.error("--max-samples applies to evaluation")
    if not prepare_only and not prior.is_file():
        parser.error(f"Missing refinement prior at {prior}")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    reference, clean = prepare(args.dataset, bundle, args.prepare_training, args.workers)
    if prepare_only:
        return
    limit = args.max_samples
    if limit is not None and limit >= reference["samples"]:
        parser.error("For a full test omit --max-samples")
    name = args.dataset
    runs = ROOT / "runs" / name
    debug = f"debug_first_{limit:06d}" if limit else ""
    test = runs / "test" / debug
    fit = runs / "refine" / debug
    options = ["--max-samples", limit] if limit else []
    runs.mkdir(parents=True, exist_ok=True)
    with (runs / (".reproduce-" + (debug or "full") + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        invoke("run.py", "test", name, "--cache-dir", clean, "--steps", reference["ddpm_steps"], "--seed", reference["seed"],
               "--batch-size", 32, "--precision", "bf16", *options)
        invoke("run.py", "refine", name, "--cache-dir", clean, "--evaluation-dir", test, "--output-dir", fit,
               "--pose-prior", prior, "--iterations", 500, "--batch-size", 32,
               "--learning-rate", reference["refinement_config"]["learning_rate"])
        report(test, fit, reference, limit or reference["samples"])


if __name__ == "__main__":
    main()
