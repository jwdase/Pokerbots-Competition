"""
Main CFR training loop.
1. Generate data with current network
2. Train network on regret data
3. Repeat
"""

import torch
from network import ValueNetwork
from mp_runner import run_parallel_actors
from train import train_network


def main(
    num_iterations=10,
    num_workers=4,
    batch_size=5_000,
    train_epochs=5,
    train_batch_size=10_000,
    per_round_data = 100_000,
    total_data = 100_000_000,
    lr=1e-3,
    save_every=5,
    checkpoint_path="checkpoints/model"
):
    """
    Main CFR training loop.
    
    Args:
        num_iterations: Number of data generation + training cycles
        num_workers: Number of parallel actors for data generation
        batch_size: Batch size for actor traversals
        train_epochs: Epochs per training iteration
        train_batch_size: Batch size for network training
        lr: Learning rate
        save_every: Save checkpoint every N iterations
        checkpoint_path: Path prefix for saving models
    """

    print(f"Will train on cuda: {torch.cuda.is_available()}")
    
    # Initialize network
    network = ValueNetwork()
    
    # Optional: load existing checkpoint
    # network.load_state_dict(torch.load("checkpoints/model_latest.pt"))
    
    all_losses = []
    
    for iteration in range(num_iterations):
        print(f"\n{'='*50}")
        print(f"Iteration {iteration + 1}/{num_iterations}")
        print(f"{'='*50}")
        
        # Step 1: Generate data with current network
        print(f"\n[1/2] Generating training data...")
        training_data = run_parallel_actors(
            num_workers=num_workers,
            per_round_data=per_round_data,
            batch_size=batch_size,
            total_data=total_data,
            network=network
        )
        print(f"Generated data shape: {training_data.shape}")
        
        # Step 2: Train network on generated data
        print(f"\n[2/2] Training network...")
        network, losses = train_network(
            network=network,
            training_data=training_data,
            epochs=train_epochs,
            batch_size=train_batch_size,
            lr=lr
        )
        all_losses.extend(losses)
        
        # Save checkpoint
        if (iteration + 1) % save_every == 0:
            path = f"{checkpoint_path}_iter{iteration + 1}.pt"
            torch.save(network.state_dict(), path)
            print(f"Saved checkpoint: {path}")
        
        # Always save latest
        torch.save(network.state_dict(), f"{checkpoint_path}_latest.pt")
    
    print(f"\n{'='*50}")
    print("Training complete!")
    print(f"Final loss: {all_losses[-1]:.6f}")
    
    return network, all_losses


if __name__ == "__main__":
    import os
    
    # Create checkpoint directory
    os.makedirs("checkpoints", exist_ok=True)

    network, losses = main(
        num_iterations=20,
        num_workers=4,
        batch_size=5_000,
        train_epochs=5,
        train_batch_size=100_000,
        per_round_data=1_000_000,
        total_data=120_000_000,
        lr=1e-3,
        save_every=5,
    )
    
    # Save final model
    torch.save(network.state_dict(), "checkpoints/model_final.pt")
    
    # Optional: save loss history
    torch.save(losses, "checkpoints/loss_history.pt")