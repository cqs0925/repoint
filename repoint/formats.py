"""Read identifiers embedded in previously published checkpoints and caches."""


def format_name(value):
    if isinstance(value, str) and value.startswith(("unipoint-", "unipoint_")):
        return "repoint" + value[len("unipoint"):]
    return value
