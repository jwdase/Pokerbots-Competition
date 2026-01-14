import os
import time
import itertools
from dataclasses import dataclass
from typing import Tuple, Optional, List

import torch
import torch.multiprocessing as mp


@dataclass
class BatchMsg:
    worker_id: int
    batch_id: int
    states_cpu: torch.Tensor  # CPU tensor


@dataclass
class ResultMsg:
    batch_id: int
    values_cpu: torch.Tensor  # CPU tensor


STOP = "STOP"


class TinyValueNet(torch.nn.Module):
    def __init__(self, d_in: int, d_hidden: int = 256, d_out: int = 64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, d_hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(d_hidden, d_out),
        )

    def forward(self, x):
        return self.net(x)


def cpu_worker(
    worker_id: int,
    cpu_to_lb: mp.Queue,
    my_results: mp.Queue,
    *,
    d_state: int,
    batch_size: int,
    max_batches: int,
    print_every: int = 2,
):
    torch.set_num_threads(1)

    t0 = time.time()
    for batch_id in range(max_batches):
        # Replace with your GameState->tensor encoding
        states = torch.randn(batch_size, d_state, dtype=torch.float32)

        cpu_to_lb.put(BatchMsg(worker_id=worker_id, batch_id=batch_id, states_cpu=states))

        res = my_results.get()  # guaranteed ours
        if res == STOP:
            return
        assert isinstance(res, ResultMsg)
        assert res.batch_id == batch_id

        if (batch_id + 1) % print_every == 0:
            dt = time.time() - t0
            print(
                f"[CPU {worker_id}] {batch_id+1}/{max_batches} batches "
                f"elapsed={dt:.2f}s avg_batch={dt/(batch_id+1):.4f}s"
            )

    cpu_to_lb.put(STOP)


def load_balancer(
    cpu_to_lb: mp.Queue,
    lb_to_gpu: Tuple[mp.Queue, ...],
    n_cpu_workers: int,
):
    rr = itertools.cycle(range(len(lb_to_gpu)))
    finished = 0

    while True:
        msg = cpu_to_lb.get()
        if msg == STOP:
            finished += 1
            if finished >= n_cpu_workers:
                for q in lb_to_gpu:
                    q.put(STOP)
                return
            continue

        assert isinstance(msg, BatchMsg)
        gid = next(rr)
        lb_to_gpu[gid].put(msg)


def gpu_worker(
    local_gpu_index: int,
    lb_to_gpu: mp.Queue,
    result_queues: List[mp.Queue],
    *,
    d_state: int,
    d_out: int,
    device: str,
    microbatch: Optional[int] = 1024,
):
    torch.set_num_threads(1)
    dev = torch.device(device)

    model = TinyValueNet(d_in=d_state, d_out=d_out).to(dev).eval()

    with torch.inference_mode():
        while True:
            msg = lb_to_gpu.get()
            if msg == STOP:
                # tell everyone to stop (LB will send STOP once all CPU workers finish)
                for q in result_queues:
                    q.put(STOP)
                return

            assert isinstance(msg, BatchMsg)
            x = msg.states_cpu.to(dev, non_blocking=False)

            if microbatch is None:
                y = model(x)
            else:
                outs = []
                for i in range(0, x.shape[0], microbatch):
                    outs.append(model(x[i:i + microbatch]))
                y = torch.cat(outs, dim=0)

            y_cpu = y.to("cpu", non_blocking=False)
            result_queues[msg.worker_id].put(ResultMsg(batch_id=msg.batch_id, values_cpu=y_cpu))


def main():
    # ---- node facts ----
    # You said: 2 GPUs, 32 cores
    n_gpus = 2

    # ---- knobs to start with ----
    n_cpu_workers = 12          # good starting point on 32 cores
    batch_size = 4096           # start here; later try 30000
    max_batches = 30            # per CPU worker
    d_state = 256
    d_out = 64

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available on this node.")

    visible = torch.cuda.device_count()
    if visible < n_gpus:
        raise RuntimeError(f"Only {visible} CUDA devices visible, but n_gpus={n_gpus} requested.")

    mp.set_start_method("spawn", force=True)

    cpu_to_lb = mp.Queue(maxsize=64)
    lb_to_gpu = tuple(mp.Queue(maxsize=16) for _ in range(n_gpus))
    result_queues = [mp.Queue(maxsize=16) for _ in range(n_cpu_workers)]

    procs = []

    # Load balancer
    lb = mp.Process(target=load_balancer, args=(cpu_to_lb, lb_to_gpu, n_cpu_workers), daemon=True)
    lb.start()
    procs.append(lb)

    # GPU workers (one per GPU)
    for gid in range(n_gpus):
        p = mp.Process(
            target=gpu_worker,
            args=(gid, lb_to_gpu[gid], result_queues),
            kwargs=dict(d_state=d_state, d_out=d_out, device=f"cuda:{gid}", microbatch=1024),
            daemon=True,
        )
        p.start()
        procs.append(p)

    # CPU workers
    for wid in range(n_cpu_workers):
        p = mp.Process(
            target=cpu_worker,
            args=(wid, cpu_to_lb, result_queues[wid]),
            kwargs=dict(d_state=d_state, batch_size=batch_size, max_batches=max_batches, print_every=5),
            daemon=True,
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
