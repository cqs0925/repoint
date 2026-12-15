"""Locate the released initialization by role and point count in its ZIP manifest."""
import json
from pathlib import Path


# Private component ZIPs written before the public filenames were introduced.
OLD_PARENTS = {"synthetic_300.pt": "pt004.pt", "synthetic_1000.pt": "pt015_epoch85.pt"}


def same_parent_aliases(left, right):
    a, b = Path(left), Path(right)
    return (a.parent.resolve() == b.parent.resolve() and a.parent.name == "pretrain"
            and (OLD_PARENTS.get(a.name) == b.name or OLD_PARENTS.get(b.name) == a.name))


def parent_members(manifest, count):
    return {row["path"] for row in manifest["files"]
            if row.get("role") == "transfer_initialization" and row.get("num_points") == count
            and Path(row["path"]).parent == Path("checkpoints/pretrain")}


def installed_parent(path):
    """Also accept the filenames stored by an earlier release's combined or component ZIP."""
    if path.is_file() or path.parent.name != "pretrain":
        return path
    points = {"synthetic_300.pt": 300, "synthetic_1000.pt": 1000}.get(path.name)
    if points is None:
        return path
    checkpoint_dir = path.parent.parent
    manifests = [checkpoint_dir / "MANIFEST.json", *(checkpoint_dir / "manifests").glob("*.json")]
    files = set()
    for file in manifests:
        if file.is_file():
            manifest = json.loads(file.read_text())
            files.update(path.with_name(Path(member).name) for member in parent_members(manifest, points))
    matches = [candidate for candidate in files if candidate.is_file()]
    if len(matches) > 1:
        raise ValueError(f"Multiple {points}-point initializations are installed. Set the explicit checkpoint path.")
    if matches:
        return matches[0]
    # Early installers copied the requested weights but did not install the ZIP manifests.
    old = path.with_name(OLD_PARENTS[path.name])
    return old if not any(file.is_file() for file in manifests) and old.is_file() else path
