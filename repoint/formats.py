"""Read project-namespaced identifiers in checkpoints, caches and saved evaluations."""
import re


# The suffix carries the serialized role and version. Earlier writers used
# their own *point project prefix with the same payload layout.
_PROJECT_PREFIX = re.compile(r"^[a-z]+point(?=[_-])")


def format_name(value):
    if isinstance(value, str):
        return _PROJECT_PREFIX.sub("repoint", value, count=1)
    return value


def checkpoint_identity(identity):
    """Normalize the Bridge fields for comparison; hash the original record on disk."""
    fields = {"repoint_checkpoint", "repoint_checkpoint_sha256"}
    result = {}
    namespaces = set()
    for key, value in identity.items():
        name = format_name(key)
        if name in fields:
            namespaces.add(key.split("_", 1)[0])
            if len(namespaces) > 1:
                raise ValueError("Conflicting Bridge checkpoint fields in evaluation identity")
            key = name
        result[key] = value
    return result
