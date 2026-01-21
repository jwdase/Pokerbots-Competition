import torch
import torch.multiprocessing as mp
from actor import Actor
from config import TensorIndex, NUM_MOVES
from network import ValueNetwork

mp.set_start_method('spawn', force=True)



def worker_fn(worker_id, shared_memory, batch_size, state_dict, rounds, per_round_data):
    """
    Worker function that creates its own network from shared state_dict.
    """
    # Create network in worker process and load weights
    network = ValueNetwork()
    network.load_state_dict(state_dict)
    network.eval()  # Set to eval mode for inference
    
    actor = Actor(
        network=network,
        data_capacity=per_round_data,
        shared_memory=shared_memory,
        worker_id=worker_id
    )
    
    print(f"Worker {worker_id} starting...")

    for i in range(rounds):
        # Calculation for where to enter data on index

        index = (worker_id + i) * per_round_data
        actor.run_batch_data_gen(
            batch_size=batch_size,
            index=index
            )

    print(f"Worker {worker_id} finished")


def run_parallel_actors(num_workers=4, per_round_data = 40_000, batch_size=500, total_data=1_000_000, network=None):
    """
    Launch multiple actor processes with shared memory pool.
    Each worker gets a copy of the network weights.
    """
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
    shared_memory = torch.zeros((total_data, row_size), dtype=torch.float32)
    shared_memory.share_memory_()

    # Figures out the number of rounds per a work - must be an int
    rounds = int(total_data / (num_workers * per_round_data))
    
    # Spawn worker processes
    processes = []
    for i in range(num_workers):
        p = mp.Process(
            target=worker_fn,
            args=(i, shared_memory, batch_size, state_dict, rounds, per_round_data)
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
    
    data = run_parallel_actors(num_workers=4, batch_size=500, per_round_data=40_000, total_data=320_000, network=network)
    print(f"Collected data shape: {data.shape}")
    torch.save(data, "training_data.pt")