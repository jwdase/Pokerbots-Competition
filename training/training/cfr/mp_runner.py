import torch
import torch.multiprocessing as mp
from actor import Actor
from config import TensorIndex, NUM_MOVES

mp.set_start_method('spawn', force=True)

DATA_CAPACITY = 1_000_000


def worker_fn(worker_id, shared_memory, write_offset, batch_size):
    actor = Actor(
        network=None,
        key=worker_id * DATA_CAPACITY,
        data_capacity=DATA_CAPACITY,
        shared_memory=shared_memory,  # Pass shared_memory to Actor
        worker_id=worker_id
    )
    
    print(f"Worker {worker_id} starting...")
    actor.run_batch_data_gen(batch_size=batch_size)
    # write_to_memory is called inside run_batch_data_gen
    print(f"Worker {worker_id} finished")


def run_parallel_actors(num_workers=4, batch_size=500):
    """
    Launch multiple actor processes with shared memory pool
    """
    
    total_capacity = num_workers * DATA_CAPACITY
    row_size = TensorIndex.LENGTH + NUM_MOVES
    
    # Create shared memory tensor
    shared_memory = torch.zeros((total_capacity, row_size), dtype=torch.float32)
    shared_memory.share_memory_()
    
    # Spawn worker processes - each gets its own slice
    processes = []
    for i in range(num_workers):
        write_offset = i * DATA_CAPACITY
        p = mp.Process(
            target=worker_fn,
            args=(i, shared_memory, write_offset, batch_size)
        )
        p.start()
        processes.append(p)
    
    # Wait for all to complete
    for p in processes:
        p.join()
    
    print(f"All workers finished")
    return shared_memory


if __name__ == "__main__":
    data = run_parallel_actors(num_workers=4, batch_size=500)
    print(f"Collected data shape: {data.shape}")
    torch.save(data, "training_data.pt")