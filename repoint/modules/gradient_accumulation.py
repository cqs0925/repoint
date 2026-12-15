"""Sample-weighted Bridge microbatches within one atomic global optimizer step."""
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import torch


def load_microbatch_policy(output, config_path, *, global_batch_size, world_size):
    """Pin an execution-only override to the unchanged recipe and rank count."""
    path = Path(output) / 'diagnostics' / 'microbatch_policy.json'
    if not path.exists():
        return None
    policy = json.loads(path.read_text())
    if not isinstance(policy, dict) or policy.get('schema') != 1:
        raise ValueError('Invalid microbatch policy schema')
    micro = policy.get('micro_batch_size')
    if type(micro) is not int or not 1 <= micro <= math.ceil(global_batch_size / world_size):
        raise ValueError('Microbatch policy exceeds the per-rank global batch')
    if policy.get('global_batch_size') != global_batch_size or policy.get('world_size') != world_size:
        raise ValueError('Microbatch policy cannot change global batch or world size')
    if policy.get('config_sha256') != hashlib.sha256(Path(config_path).read_bytes()).hexdigest():
        raise ValueError('Microbatch policy does not match the frozen configuration')
    return policy


def bridge_backward(model, clean, source, *, micro_batch_size, local_count,
                    global_count, world_size=1, precision='bf16'):
    """Accumulate the global mean, synchronizing DDP only on the final microbatch.

    All ranks execute the same number of forwards, including zero-weight dummy
    forwards for uneven tails. Draw times/innovations once for the entire local
    batch so changing the microbatch boundary does not change these random inputs.
    The caller steps optimizer/EMA and commits its cursor once after this returns.
    """
    if (type(micro_batch_size) is not int or micro_batch_size < 1
            or not 0 <= local_count <= len(clean) or global_count < 1 or world_size < 1):
        raise ValueError('Invalid microbatch counts')
    bridge = model.module if hasattr(model, 'module') else model
    with torch.no_grad():
        times = bridge.sample_time(len(clean), clean.device)
        innovations = torch.randn_like(clean, dtype=torch.float32)
    maximum_local_count = math.ceil(global_count/world_size)
    steps = math.ceil(maximum_local_count/micro_batch_size)
    total = torch.zeros((), dtype=torch.float64, device=clean.device)
    for step in range(steps):
        first = step*micro_batch_size
        count = max(0, min(micro_batch_size, local_count-first))
        selection = slice(first, first+count) if count else slice(0, 1)
        sync = (model.no_sync() if step+1 < steps and hasattr(model, 'no_sync') else nullcontext())
        # no_sync must include the DDP forward, not just backward.
        with sync:
            autocast = (torch.autocast(device_type=clean.device.type, dtype=torch.bfloat16)
                        if precision == 'bf16' else nullcontext())
            with autocast:
                loss = model(clean[selection], source[selection],
                             time=times[selection], noise=innovations[selection])
            (loss*(world_size*count/global_count)).backward()
        total += loss.detach().double()*count
    return total/max(1, local_count)


def joint_backward(model, clean, source, batch, *, micro_batch_size, local_count,
                   global_count, world_size=1, precision='bf16'):
    """Attached Bridge/body global means, including uneven-rank dummy forwards."""
    if (type(micro_batch_size) is not int or micro_batch_size < 1
            or not 0 <= local_count <= len(clean) or global_count < 1 or world_size < 1):
        raise ValueError('Invalid joint microbatch counts')
    combined = model.module if hasattr(model, 'module') else model
    with torch.no_grad():
        times = combined.bridge.sample_time(len(clean), clean.device)
        noise = torch.randn_like(clean, dtype=torch.float32)
    steps = math.ceil(math.ceil(global_count / world_size) / micro_batch_size)
    totals = {}
    for step in range(steps):
        first = step * micro_batch_size
        count = max(0, min(micro_batch_size, local_count - first))
        selection = slice(first, first + count) if count else slice(0, 1)
        labels = {key: batch[key][selection] for key in ('pose', 'betas', 'genders', 'sensor_radius_m')}
        sync = model.no_sync() if step + 1 < steps and hasattr(model, 'no_sync') else nullcontext()
        with sync:
            context = (torch.autocast(device_type=clean.device.type, dtype=torch.bfloat16)
                       if precision == 'bf16' else nullcontext())
            with context:
                result = model(clean[selection], source[selection], labels=labels,
                               time=times[selection], noise=noise[selection])
            (result['loss'] * (world_size * count / global_count)).backward()
        for key, value in result.items():
            totals[key] = totals.get(key, 0.) + value.detach().double() * count
    return {key: value / max(1, local_count) for key, value in totals.items()}
