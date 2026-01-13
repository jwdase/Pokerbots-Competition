import multiprocessing as mp
import os
import time

def worker(worker_id: int, output_queue: mp.Queue):
    """Runs in a separate process."""
    pid = os.getpid()
    total = 0
    for i in range(100_000_000):
        total += i * worker_id
    output_queue.put((worker_id, pid, total))

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    num_workers = 4
    output_queue = mp.Queue()

    processes = []
    for i in range(num_workers):
        p = mp.Process(target=worker, args=(i, output_queue))
        p.start()
        processes.append(p)

    for _ in range(num_workers):
        result = output_queue.get()
        print("Result:", result)

    for p in processes:
        p.join()
