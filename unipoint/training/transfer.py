"""Explicit downstream adaptation of the pretrained clean-XYZ Bridge."""

import torch


def adaptation_mode(config):
    specification = config.get("adaptation")
    if specification is None:
        return "full"
    if not isinstance(specification, dict) or set(specification) != {"mode"}:
        raise ValueError("adaptation must contain only mode")
    mode = specification["mode"]
    if mode not in ("frozen", "head", "full"):
        raise ValueError("adaptation.mode must be frozen, head or full")
    if "initialization" not in config:
        raise ValueError("Adaptation requires explicit pretrained initialization")
    return mode


def validate_objective_policy(policy, mode):
    """Keep exact objectives unless a full-training noise transfer is explicit."""
    if policy not in ("exact", "noise_scale_only"):
        raise ValueError("initialization.objective_policy must be exact or noise_scale_only")
    if policy == "noise_scale_only" and mode != "full":
        raise ValueError("initialization.objective_policy=noise_scale_only requires full all-parameter adaptation")


def validate_objective_transfer(source_config, target_config, *, policy="exact", mode="full"):
    """Validate a narrow objective change and describe its complete provenance."""
    validate_objective_policy(policy, mode)
    if not isinstance(source_config, dict) or not isinstance(target_config, dict):
        raise ValueError("Initialization objective settings differ from the new training stage")
    fields = set(source_config) | set(target_config)
    changed = sorted(key for key in fields
                     if key not in source_config or key not in target_config
                     or source_config[key] != target_config[key])
    if policy == "exact" and changed:
        raise ValueError("Initialization objective settings differ from the new training stage")
    if policy == "noise_scale_only" and (
            set(source_config) != set(target_config) or set(changed) - {"noise_scale"}):
        raise ValueError("Initialization objective settings differ: noise_scale_only permits changing only noise_scale")
    return {"policy": policy, "source_bridge_config": dict(source_config),
            "target_bridge_config": dict(target_config), "changed_fields": changed}


def configure_adaptation(model, config):
    """Select actual optimizer parameters without changing any model tensor."""
    mode = adaptation_mode(config)
    model.requires_grad_(mode == "full")
    if mode == "head":
        head = getattr(getattr(model, "net", None), "head", None)
        if not isinstance(head, torch.nn.Linear) or head.out_features != 3:
            raise ValueError("Head adaptation requires the final clean-XYZ Linear head")
        head.requires_grad_(True)
    names = [name for name, value in model.named_parameters() if value.requires_grad]
    total = sum(value.numel() for value in model.parameters())
    trainable = sum(value.numel() for value in model.parameters() if value.requires_grad)
    if mode == "head" and names != ["net.head.weight", "net.head.bias"]:
        raise ValueError("Head adaptation must select only net.head.weight and net.head.bias")
    return {"mode": mode, "model_parameters": total,
            "trainable_parameters": trainable, "frozen_parameters": total - trainable,
            "trainable_parameter_names": names,
            "head_definition": "final_clean_xyz_linear" if mode == "head" else None,
            "updates_enabled": mode != "frozen", "optimizer_updates": 0}


def train_mode(model, mode):
    """A frozen feature extractor keeps deterministic inference behaviour."""
    if mode == "full":
        model.train()
    else:
        model.eval()
        if mode == "head":
            model.net.head.train()


def validate_group_count_transfer(source_config, target_config, source_points, target_points):
    """Explicit FPS-group-count ablation; every learned tensor stays identical."""
    source, target = dict(source_config), dict(target_config)
    source_groups, target_groups = source.pop("num_groups", None), target.pop("num_groups", None)
    if source != target or source.get("tokenizer") != "pointnet_group":
        raise ValueError("Group-count transfer allows only num_groups to change for pointnet_group")
    validate_dynamic_point_transfer(source_config, source_points, source_points)
    validate_dynamic_point_transfer(target_config, target_points, target_points)
    return {"policy": "fps_groups_only", "source_num_groups": source_groups,
            "target_num_groups": target_groups, "group_size": target_config["group_size"],
            "learned_parameters_changed": False, "strict_state_dict": True}


def validate_group_size_transfer(source_config, target_config, source_points, target_points):
    """Explicit KNN-size ablation; every learned tensor stays identical.

    ``group_size`` controls only how many coordinate neighbors enter the shared
    PointNet.  It is not a learned tensor axis, so K=32 -> K=1 can retain the
    exact parent state dict while changing only the grouping operation.
    """
    source, target = dict(source_config), dict(target_config)
    source_size, target_size = source.pop("group_size", None), target.pop("group_size", None)
    if source != target or source.get("tokenizer") != "pointnet_group":
        raise ValueError("Group-size transfer allows only group_size to change for pointnet_group")
    if source_size == target_size:
        raise ValueError("Group-size transfer requires group_size to change")
    validate_dynamic_point_transfer(source_config, source_points, source_points)
    validate_dynamic_point_transfer(target_config, target_points, target_points)
    return {"policy": "knn_size_only", "source_group_size": source_size,
            "target_group_size": target_size, "num_groups": target_config["num_groups"],
            "learned_parameters_changed": False, "strict_state_dict": True}


def validate_tokenizer_transfer(source_config, target_config, source_points, target_points):
    """KNN-patch to all-point Voronoi pooling with identical learned tensors."""
    source, target = dict(source_config), dict(target_config)
    source_kind, target_kind = source.pop("tokenizer", None), target.pop("tokenizer", None)
    if (source != target or source_kind != "pointnet_group"
            or target_kind != "fps_voronoi"):
        raise ValueError(
            "Tokenizer transfer allows only pointnet_group to fps_voronoi with identical settings")
    validate_dynamic_point_transfer(source_config, source_points, source_points)
    validate_dynamic_point_transfer(target_config, target_points, target_points)
    return {
        "policy": "pointnet_group_to_fps_voronoi",
        "source_tokenizer": source_kind,
        "target_tokenizer": target_kind,
        "num_groups": target_config["num_groups"],
        "source_grouping": "overlapping_knn_patches",
        "target_grouping": "nonoverlapping_nearest_fps_partition_all_points",
        "target_pooling": "mean",
        "group_size_compatibility_field": target_config["group_size"],
        "learned_parameters_changed": False,
        "strict_state_dict": True,
    }


def validate_dynamic_point_transfer(model_config, source_points, target_points):
    """Accept variable N only for coordinate-defined point/group tokenization.

    No accepted parameter has an axis tied to N; strict state_dict loading
    checks every learned parameter shape while the same network maps [B,N,3]
    to [B,N,3].
    """
    if (type(source_points) is not int or source_points < 1
            or type(target_points) is not int or target_points < 1):
        raise ValueError("Dynamic transfer requires positive source and target point counts")
    tokenizer = model_config["tokenizer"]
    if tokenizer not in ("linear", "mlp", "pointnet_group", "fps_voronoi"):
        raise ValueError("dynamic_xyz transfer supports only linear/mlp/pointnet_group/fps_voronoi tokenizers")
    if tokenizer in ("pointnet_group", "fps_voronoi"):
        groups, group_size = model_config["num_groups"], model_config["group_size"]
        minimum = max(groups, group_size) if tokenizer == "pointnet_group" else groups
        if (type(groups) is not int or type(group_size) is not int or min(groups, group_size) < 1
                or min(source_points, target_points) < minimum):
            raise ValueError("Dynamic grouped transfer must retain valid FPS/group counts")
    if model_config.get("positional_encoding", "none") not in ("none", "pointrope"):
        raise ValueError("dynamic_xyz transfer requires coordinate-based positional encoding")
    return {"policy": "dynamic_xyz", "source_num_points": source_points,
            "target_num_points": target_points,
            "parameter_axis_depends_on_point_count": False,
            "basis": ({
                "pointnet_group": "fixed_fps_knn_groups_coordinate_positions_point_propagation_strict_state_dict",
                "fps_voronoi": "fps_voronoi_all_point_partition_coordinate_positions_point_propagation_strict_state_dict",
            }.get(tokenizer, "pointwise_tokens_coordinate_positions_strict_state_dict")),
            **({"num_groups": groups, "group_size": group_size}
               if tokenizer in ("pointnet_group", "fps_voronoi") else {})}
