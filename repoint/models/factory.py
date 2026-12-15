"""Construct and restore paired Schrödinger bridge models."""
from repoint.models.bridge import BridgeConfig, RestorationBridge
from repoint.models.transformer import PointDenoiser, DenoiserConfig


def process_type(checkpoint):
    """Read process identity before an optional EMA weight-role marker."""
    kind = checkpoint.get('process_type', checkpoint.get('model_type'))
    if kind == 'schrodinger_bridge':
        return kind
    raise ValueError(f'This package requires a schrodinger_bridge checkpoint, got {kind!r}')


def build_denoiser(model_config, process_config=None, model_type='schrodinger_bridge'):
    if model_type != 'schrodinger_bridge':
        raise ValueError('This package supports only schrodinger_bridge')
    config = model_config if isinstance(model_config, DenoiserConfig) else DenoiserConfig(**model_config)
    numerical = process_config if isinstance(process_config, BridgeConfig) else BridgeConfig(**(process_config or {}))
    return RestorationBridge(PointDenoiser(config), numerical)


def denoiser_from_checkpoint(checkpoint):
    kind = process_type(checkpoint)
    config_key = 'bridge_config'
    if config_key not in checkpoint:
        raise ValueError(f'{kind} checkpoint is missing {config_key}')
    if not isinstance(checkpoint[config_key], dict) or checkpoint[config_key].get("endpoint_frame") != "source_frame_v1":
        raise ValueError("Bridge checkpoint requires explicit source_frame_v1 endpoint_frame")
    denoiser = build_denoiser(checkpoint['model_config'], checkpoint[config_key], kind)
    denoiser.load_state_dict(checkpoint['model'], strict=True)
    return denoiser


def process_metadata(denoiser):
    if getattr(denoiser, 'model_type', None) != 'schrodinger_bridge':
        raise ValueError('Expected a paired Schrödinger bridge model')
    return {'model_type': 'schrodinger_bridge', 'process_type': 'schrodinger_bridge',
            'bridge_config': denoiser.config.serialized()}


def default_method(denoiser):
    if getattr(denoiser, 'model_type', None) != 'schrodinger_bridge':
        raise ValueError('Expected a paired Schrödinger bridge model')
    return 'ddpm'


def network_evaluations(steps, method):
    if method not in ("ddpm",):
        raise ValueError('Bridge sampling requires ddpm only')
    return steps
