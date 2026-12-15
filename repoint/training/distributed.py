"""DDP with deterministic global batches and coordinated single/multi-node I/O."""

import datetime
import math
import os
import traceback

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler


def resize_recovery(record, world_size, allowed_from, *, global_step, seed, epoch, next_batch):
    """Explicit hardware transition; never alter optimizer, sample cursor or schedule."""
    old = record['world_size']
    if allowed_from != old or old == world_size or world_size < 1:
        raise ValueError('World-size change requires explicit authorization for the recorded source size')
    seeds = [seed + 4000001 + global_step + rank for rank in range(1, world_size)]
    metadata = {key: value for key, value in record.items() if key != 'rng_by_rank'}
    transition = dict(from_world_size=old, to_world_size=world_size, at_global_step=global_step,
        epoch=epoch, next_batch=next_batch, global_batch_size=record['global_batch_size'],
        policy='preserve existing rank RNG; deterministically seed new ranks; exact optimizer and cursor',
        bitwise_equivalent_to_old_world_size=False)
    metadata.update(world_size=world_size,
        per_rank_batch_sizes=[len(range(rank, record['global_batch_size'], world_size)) for rank in range(world_size)],
        world_size_transitions=[*record.get('world_size_transitions', []), transition],
        rng_transition={**transition, 'rank_zero': 'preserved_recovery_rng', 'other_rank_seeds': seeds})
    states = [record['rng_by_rank'][rank] if rank < old else None for rank in range(world_size)]
    return metadata, states


class GlobalBatchShard(Sampler):
    """Shard each existing global batch; an empty rank executes a zero-weight row."""
    def __init__(self, sampler, rank, world_size):
        if not 0 <= rank < world_size:
            raise ValueError("Invalid global batch shard rank")
        self.sampler, self.rank, self.world_size = sampler, rank, world_size

    @property
    def total_batches(self):
        return self.sampler.total_batches

    def set_cursor(self, epoch, next_batch):
        self.sampler.set_cursor(epoch, next_batch)

    def global_count(self, batch):
        return min(self.sampler.batch_size,
                   self.sampler.count - batch * self.sampler.batch_size)

    def local_count(self, batch):
        return len(range(self.rank, self.global_count(batch), self.world_size))

    def __iter__(self):
        for indices in self.sampler:
            local = indices[self.rank::self.world_size]
            yield local or [indices[0]]

    def __len__(self):
        return len(self.sampler)


class DistributedRuntime:
    def __init__(self):
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if self.world_size < 1 or not 0 <= self.rank < self.world_size or self.local_rank < 0:
            raise ValueError("Invalid torchrun rank environment")
        self.enabled, self.primary = self.world_size > 1, self.rank == 0
        self.device, self.owns_group = torch.device("cpu"), False

    def initialize(self, device):
        if self.enabled and device.type == "cuda":
            device = torch.device("cuda", self.local_rank)
            torch.cuda.set_device(device)
        self.device = device
        if self.enabled:
            if not dist.is_initialized():
                dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo",
                                        timeout=datetime.timedelta(hours=2))
                self.owns_group = True
            if dist.get_world_size() != self.world_size or dist.get_rank() != self.rank:
                raise ValueError("Process group differs from the torchrun rank environment")
        return device

    def close(self):
        if self.owns_group and dist.is_initialized():
            dist.destroy_process_group()

    def wrap(self, model):
        if not self.enabled:
            return model
        return DistributedDataParallel(model, broadcast_buffers=False, gradient_as_bucket_view=True,
                                       device_ids=[self.local_rank] if self.device.type == "cuda" else None)

    def primary_call(self, callback, pause_type=None):
        """All ranks wait for rank-zero diagnostics/I/O and receive its failures."""
        if not self.enabled:
            return callback()
        result = [None]
        if self.primary:
            try:
                result[0] = {"ok": True, "value": callback()}
            except BaseException as error:
                result[0] = {"ok": False, "pause": pause_type is not None and isinstance(error, pause_type),
                             "error": repr(error), "traceback": traceback.format_exc()}
        dist.broadcast_object_list(result, src=0)
        message = result[0]
        if not message["ok"]:
            if message["pause"]:
                raise pause_type()
            raise RuntimeError("Rank-zero operation failed: " + message["error"] + "\n" + message["traceback"])
        return message["value"]

    def signal(self, name):
        if not self.enabled:
            return name
        code = 2 if name == "SIGTERM" else 1 if name is not None else 0
        value = torch.tensor(code, device=self.device)
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return {0: None, 1: "SIGUSR1", 2: "SIGTERM"}[value.item()]

    def loss_statistics(self, value, local_count, global_count):
        return self.batch_statistics(value, local_count, global_count, None)[0]

    def batch_statistics(self, value, local_count, global_count, signal_name):
        """Read global loss, coverage and pause flags in one post-backward sync."""
        if not self.enabled:
            return value.item() if torch.is_tensor(value) else value, signal_name
        # A zero-weight dummy must not contribute to dataset counts or loss.
        loss = torch.as_tensor(value, dtype=torch.float64, device=self.device).detach()
        flags = torch.tensor([float(local_count), float(signal_name is not None),
                              float(signal_name == "SIGTERM")], dtype=torch.float64,
                             device=self.device)
        record = torch.cat(((loss * local_count).reshape(1), flags))
        dist.all_reduce(record)
        # One device-to-host transfer replaces several tensor truth/item reads.
        total, count, stopped, terminated = record.tolist()
        if not math.isfinite(total) or count != global_count:
            raise RuntimeError("Non-finite distributed loss or incorrect global batch coverage")
        signal = "SIGTERM" if terminated else "SIGUSR1" if stopped else None
        return total / global_count, signal

    def gather_rng(self, value):
        if not self.enabled:
            return [value]
        result = [None] * self.world_size if self.primary else None
        dist.gather_object(value, result, dst=0)
        return result

    def mean_statistics(self, values, local_count, global_count):
        """One reduction for sample-weighted joint loss diagnostics."""
        keys = sorted(values)
        vector = torch.stack([values[key].detach().double() for key in keys])
        if self.enabled:
            vector *= local_count / global_count
            dist.all_reduce(vector)
        if not bool(torch.isfinite(vector).all()):
            raise RuntimeError("Non-finite joint training statistics")
        return dict(zip(keys, vector.tolist()))

    def agree_forward_error(self, error):
        if not self.enabled:
            if error is not None:
                raise error
            return
        failed = torch.tensor(int(error is not None), device=self.device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item():
            messages = [None] * self.world_size
            dist.all_gather_object(messages, repr(error) if error is not None else None)
            raise RuntimeError("Distributed forward failed: " + repr(messages))
