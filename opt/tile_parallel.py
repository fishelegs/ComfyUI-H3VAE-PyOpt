"""Keep complete decoder batches intact when distributing spatial tiles."""

import torch
import torch.distributed as dist


def partition(count, batch, world, rank):
    """Return the local [start, stop) and common gather capacity, in tiles."""
    if count <= 0 or batch <= 0 or world <= 0 or not 0 <= rank < world:
        raise ValueError("invalid tile partition")
    groups = (count + batch - 1) // batch
    per_rank, extra = divmod(groups, world)
    first = rank * per_rank + min(rank, extra)
    last = first + per_rank + (rank < extra)
    capacity = (per_rank + bool(extra)) * batch
    return min(count, first * batch), min(count, last * batch), capacity


def decode_tiles(tiles, indices, forward, batch, group):
    """Each rank has the same input. Gather in original tile order before blending."""
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    count = len(indices)
    start, stop, capacity = partition(count, batch, world, rank)
    # Keep partial batches local. A 15-tile INT8 case differed across devices.
    fallback = count % batch != 0 or count < batch * world
    if fallback:
        # Rank 0 owns the reference. Other ranks run one batch for the output
        # metadata, then receive its pixels even if their compiled kernels differ.
        start, stop = 0, count if rank == 0 else min(count, batch)
    outputs = []
    for pos in range(start, stop, batch):
        group_indices = indices[pos : min(pos + batch, stop)]
        outputs.append(forward(torch.cat([tiles[i] for i in group_indices], dim=0)))
    if world == 1:
        return [tile for pixels in outputs for tile in pixels.split(1)]

    if fallback:
        with torch.inference_mode(False):
            pixels = outputs[0].new_empty((count, *outputs[0].shape[1:]))
            if rank == 0:
                torch.cat(outputs, out=pixels)
            src = dist.get_global_rank(group, 0) if group is not None else 0
            dist.broadcast(pixels, src=src, group=group)
        return list(pixels.split(1))

    # Pad decoded pixels only, never latent batches. Batch size affects rounding.
    padding = capacity - (stop - start)
    if padding:
        outputs.append(outputs[0].new_zeros((padding, *outputs[0].shape[1:])))
    packed = (torch.cat(outputs) if len(outputs) > 1 else outputs[0]).contiguous()
    with torch.inference_mode(False):
        gathered = packed.new_empty((world * capacity, *packed.shape[1:]))
    dist.all_gather_into_tensor(gathered, packed, group=group)
    result = []
    for i in range(world):
        lo, hi, _ = partition(count, batch, world, i)
        result.extend(gathered.narrow(0, i * capacity, hi - lo).split(1))
    return result
