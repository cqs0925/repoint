"""Parallel fixed-noise diagnostics, preserving the original logical batches."""
import hashlib
import json
import math
from pathlib import Path
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset


def load_validation_policy(output, config_path):
    """Read an explicit run-local monitoring policy without changing the recipe."""
    path = Path(output) / 'diagnostics' / 'validation_policy.json'
    if not path.exists():
        return None
    policy = json.loads(path.read_text())
    if not isinstance(policy, dict) or policy.get('schema') != 1:
        raise ValueError('Invalid validation policy schema')
    if type(policy.get('every_epochs')) is not int or policy['every_epochs'] < 1:
        raise ValueError('validation every_epochs must be a positive integer')
    if type(policy.get('distributed')) is not bool:
        raise ValueError('validation distributed must be a boolean')
    if policy.get('config_sha256') != hashlib.sha256(Path(config_path).read_bytes()).hexdigest():
        raise ValueError('Validation policy does not match the frozen configuration')
    return policy


def validation_is_due(epoch, target_epochs, every_epochs=1):
    """Epoch numbers are one-based; the final epoch always gets full validation."""
    return epoch == target_epochs or epoch % every_epochs == 0


@torch.no_grad()
def evaluate_parallel(denoiser, dataset, training, device, pause_requested, runtime):
    from unipoint.training.bridge import autocast_context, batch_loss, batch_to_device, RequestedPause
    denoiser.eval()
    size = training['batch_size']
    batches = math.ceil(len(dataset) / size)
    base = dataset
    while isinstance(base, Subset):
        base = base.dataset
    points_count = base.num_points
    owned = [list(range(i*size, min((i+1)*size, len(dataset))))
             for i in range(runtime.rank, batches, runtime.world_size)]
    per_time = []
    for time_index, value in enumerate(training['probe_times']):
        generator = torch.Generator(device=device).manual_seed(training['seed'] + 700001 + time_index)
        loader = iter(DataLoader(dataset, batch_sampler=owned, num_workers=0,
            generator=torch.Generator().manual_seed(7717)))
        totals = torch.zeros(3, dtype=torch.float64, device=device)
        error = None
        for index in range(batches):
            count = min(size, len(dataset)-index*size)
            # Every rank advances the same cheap noise stream. Only the owner
            # reads points and runs the model, retaining exact old batch/noise pairs.
            noise = torch.randn((count, points_count, 3), generator=generator,
                                device=device, dtype=torch.float32)
            if index % runtime.world_size == runtime.rank:
                try:
                    points, source = batch_to_device(next(loader), device)
                    times = torch.full((count,), value, device=device)
                    with autocast_context(device, training['precision']):
                        result = batch_loss(denoiser, points, source, time=times, noise=noise)
                    mse = (result['x_pred'].float()-points.float()).square().mean()
                    item = torch.stack((result['loss'].double()*count, mse.double()*count,
                                        torch.tensor(float(count), device=device, dtype=torch.float64)))
                    if not torch.isfinite(item).all():
                        raise RuntimeError('Nonfinite parallel diagnostic')
                    totals += item
                except Exception as exception:
                    error = exception
            if (index+1) % runtime.world_size == 0 or index+1 == batches:
                runtime.agree_forward_error(error)
                if runtime.signal('SIGUSR1' if pause_requested() else None):
                    raise RequestedPause()
        dist.all_reduce(totals)
        loss, mse, examples = totals.tolist()
        if examples != len(dataset):
            raise RuntimeError('Parallel diagnostics lost or repeated samples')
        per_time.append(dict(time=value, samples=int(examples), v_loss=loss/examples,
                             x_mse=mse/examples, bridge_loss=loss/examples))
    loss = sum(row['v_loss'] for row in per_time)/len(per_time)
    return dict(model='ema', fixed_noise=True, v_loss=loss,
        x_mse=sum(row['x_mse'] for row in per_time)/len(per_time),
        per_time=per_time, samples=len(dataset), model_type='schrodinger_bridge',
        objective=denoiser.objective, paired=True, loss=loss, bridge_loss=loss)
