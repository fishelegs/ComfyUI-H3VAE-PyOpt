import unittest
from unittest.mock import patch

import torch

from opt import kitchen_int8
from opt.tile_parallel import decode_tiles, partition


class TileParallelTests(unittest.TestCase):
    def test_whole_batches(self):
        for count in range(1, 80):
            for batch in (2, 3, 4, 8):
                for world in (1, 2, 3, 4, 8):
                    parts = [partition(count, batch, world, i) for i in range(world)]
                    self.assertEqual(
                        [j for a, b, _ in parts for j in range(a, b)],
                        list(range(count)),
                    )
                    self.assertEqual(
                        [j for a, b, _ in parts for j in range(a, b, batch)],
                        list(range(0, count, batch)),
                    )
                    self.assertTrue(
                        all(b - a <= size == parts[0][2] for a, b, size in parts)
                    )

    def test_gather_and_single_device_fallback(self):
        for count in (1, 9, 13, 15, 16, 17, 20, 28, 32, 33):
            tiles = [torch.tensor([[[i]]]) for i in range(count)]
            indices = list(reversed(range(count)))
            packed = []
            world, batch = 4, 4
            for i in range(world):
                a, b, capacity = partition(count, batch, world, i)
                packed.append(
                    torch.tensor(indices[a:b] + [0] * (capacity - (b - a))).view(
                        -1, 1, 1
                    )
                )

            for rank in range(world):
                calls = []

                def gather(out, local, group, packed=packed, rank=rank):
                    self.assertTrue(torch.equal(local, packed[rank]))
                    out.copy_(torch.cat(packed))

                def broadcast(out, src, group, indices=indices, rank=rank):
                    self.assertEqual(src, 0)
                    expected = torch.tensor(indices).view(-1, 1, 1)
                    if rank == 0:
                        self.assertTrue(torch.equal(out, expected))
                    out.copy_(expected)

                def forward(x, calls=calls):
                    calls.append(x.shape[0])
                    return x

                with torch.inference_mode(), patch("opt.tile_parallel.dist") as comm:
                    comm.get_rank.return_value = rank
                    comm.get_world_size.return_value = world
                    comm.all_gather_into_tensor.side_effect = gather
                    comm.broadcast.side_effect = broadcast
                    result = decode_tiles(tiles, indices, forward, batch, None)
                    self.assertEqual(
                        comm.broadcast.call_count, int(count < 16 or count % batch != 0)
                    )
                    self.assertEqual([t.item() for t in result], indices)
                    self.assertEqual(
                        comm.all_gather_into_tensor.call_count,
                        int(count >= 16 and count % batch == 0),
                    )
                    self.assertTrue(
                        all(n == batch or n == count % batch for n in calls)
                    )

    def test_single_source_check(self):
        layer = torch.nn.Linear(16, 4).eval()

        def quantize(weight, stochastic_rounding):
            return weight.to(torch.int8), torch.ones(4)

        with patch.object(
            kitchen_int8,
            "_validate_source_linear",
            wraps=kitchen_int8._validate_source_linear,
        ) as check:
            kitchen_int8.KitchenInt8Linear(layer, quantize_fn=quantize)
            check.assert_called_once_with(layer, require_cuda=False)


if __name__ == "__main__":
    unittest.main()
