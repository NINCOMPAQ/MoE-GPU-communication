"""Correctness-checked NCCL all_to_all_single baseline; launch with torchrun."""
import argparse
import datetime
import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist


def matrix(n, size, pattern):
    # Constant source volume across workloads; int32 elements, including local traffic.
    rows = []
    for i in range(n):
        weights = [1] * n if pattern == 'balanced' else [n * 4 if j == 0 else 1 for j in range(n)]
        row = [size * w // sum(weights) for w in weights]
        row[-1] += size - sum(row)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--iterations', type=int, default=50)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--sizes', type=int, nargs='+', default=[4096, 262144, 4194304])
    a = p.parse_args()
    rank = int(os.environ['RANK'])
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=120))
    n = dist.get_world_size()
    results = []
    for pattern in ['balanced', 'hotspot']:
        for size in a.sizes:
            traffic = matrix(n, size, pattern)
            sends = traffic[rank]
            recvs = [traffic[i][rank] for i in range(n)]
            source = torch.cat([torch.full((count,), rank * n + j, dtype=torch.int32, device='cuda') for j, count in enumerate(sends)])
            target = torch.empty(sum(recvs), dtype=torch.int32, device='cuda')
            def transfer():
                dist.all_to_all_single(target, source, output_split_sizes=recvs, input_split_sizes=sends)
            transfer()
            torch.cuda.synchronize()
            offset = 0
            valid = True
            for sender, count in enumerate(recvs):
                valid &= bool(torch.all(target[offset:offset+count] == sender*n+rank).item())
                offset += count
            flag = torch.tensor(int(valid), device='cuda')
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            if not flag.item():
                raise RuntimeError('Payload verification failed')
            for _ in range(a.warmup):
                transfer()
            torch.cuda.synchronize()
            samples = []
            for _ in range(a.iterations):
                dist.barrier()
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                transfer()
                torch.cuda.synchronize()
                samples.append((time.perf_counter_ns()-start)/1000)
            # Reduce aligned iterations AFTER timing, so metric is maximum rank completion.
            times = torch.tensor(samples, device='cuda', dtype=torch.float64)
            dist.all_reduce(times, op=dist.ReduceOp.MAX)
            samples = times.cpu().tolist()
            ordered = sorted(samples)
            remote_bytes = 4 * sum(traffic[i][j] for i in range(n) for j in range(n) if i != j)
            row = dict(pattern=pattern, elements_per_rank=size, traffic_bytes=[[4*x for x in r] for r in traffic],
                       verified=True, median_us=statistics.median(samples), p95_us=ordered[min(len(ordered)-1, int(.95*len(ordered)))],
                       remote_bytes=remote_bytes, aggregate_remote_GBps=remote_bytes/(statistics.median(samples)*1000), samples_us=samples)
            results.append(row)
            if rank == 0:
                print(f'{pattern} {size*4:,} bytes/rank: {row["median_us"]:.1f} us; {row["aggregate_remote_GBps"]:.2f} GB/s', flush=True)
    if rank == 0:
        data = dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), torch=torch.__version__, cuda=torch.version.cuda,
                    nccl=torch.cuda.nccl.version(), gpu=torch.cuda.get_device_name(), visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                    host=platform.node(), world_size=n, method='nccl_all_to_all_single', warmup=a.warmup, iterations=a.iterations, results=results)
        Path(a.output).write_text(json.dumps(data, indent=2)+'\n')
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
