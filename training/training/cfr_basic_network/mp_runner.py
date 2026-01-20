import torch
import torch.multiprocessing as mp
from actor import Actor
from config import TensorIndex, NUM_MOVES
from network import ValueNetwork

mp.set_start_method('spawn', force=True)

DATA_CAPACITY = 1_000_000


def worker_fn(worker_id, shared_memory, write_offset, batch_size, state_dict):
    """
    Worker function that creates its own network from shared state_dict.
    """
    # Create network in worker process and load weights
    network = ValueNetwork()
    network.load_state_dict(state_dict)
    network.eval()  # Set to eval mode for inference
    
    actor = Actor(
        network=network,
        key=worker_id * DATA_CAPACITY,
        data_capacity=DATA_CAPACITY,
        shared_memory=shared_memory,
        worker_id=worker_id
    )
    
    print(f"Worker {worker_id} starting...")
    actor.run_batch_data_gen(batch_size=batch_size)
    print(f"Worker {worker_id} finished")


def run_parallel_actors(num_workers=4, batch_size=500, network=None):
    """
    Launch multiple actor processes with shared memory pool.
    Each worker gets a copy of the network weights.
    """
    total_capacity = num_workers * DATA_CAPACITY
    row_size = TensorIndex.LENGTH + NUM_MOVES
    
    # Create network if not provided
    if network is None:
        network = ValueNetwork()
    
    # Get state dict - this can be pickled and sent to workers
    state_dict = network.state_dict()
    
    # Move state_dict tensors to shared memory for efficiency
    for key in state_dict:
        state_dict[key] = state_dict[key].share_memory_()
    
    # Create shared memory tensor for training data
    shared_memory = torch.zeros((total_capacity, row_size), dtype=torch.float32)
    shared_memory.share_memory_()
    
    # Spawn worker processes
    processes = []
    for i in range(num_workers):
        write_offset = i * DATA_CAPACITY
        p = mp.Process(
            target=worker_fn,
            args=(i, shared_memory, write_offset, batch_size, state_dict)
        )
        p.start()
        processes.append(p)
    
    # Wait for all to complete
    for p in processes:
        p.join()
    
    print(f"All workers finished")
    return shared_memory


if __name__ == "__main__":
    # Create and optionally load a trained network
    network = ValueNetwork()
    # network.load_state_dict(torch.load("model.pt"))  # If you have saved weights
    
    data = run_parallel_actors(num_workers=4, batch_size=500, network=network)
    print(f"Collected data shape: {data.shape}")
    torch.save(data, "training_data.pt")