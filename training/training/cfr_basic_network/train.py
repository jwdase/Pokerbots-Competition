"""
Functions for training out 
"""

import torch.optim as optim
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import TensorIndex
from network import ValueNetwork


def train_network(network, training_data, epochs=10, batch_size=256, lr=1e-3, num_workers=4):
    """
    Train the network on CFR regret data.
    
    Args:
        network: ValueNetwork instance
        training_data: Tensor of shape [N, LENGTH + NUM_MOVES]
                       First LENGTH columns are states, last NUM_MOVES are target regrets
        epochs: Number of training epochs
        batch_size: Batch size for training
        lr: Learning rate
        num_workers: Number of parallel data loading workers
    
    Returns:
        Trained network, list of losses
    """
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = network.to(device)
    network.train()
    
    optimizer = optim.Adam(network.parameters(), lr=lr)
    criterion = MaskedMSELoss()
    
    # Split data into states and targets
    states = training_data[:, :TensorIndex.LENGTH]
    targets = training_data[:, TensorIndex.LENGTH:]
    
    # Filter out zero rows (unused capacity)
    nonzero_mask = targets.sum(dim=1) > 0
    states = states[nonzero_mask]
    targets = targets[nonzero_mask]
    
    n_samples = states.shape[0]
    print(f"Training on {n_samples} samples")
    
    # Create DataLoader
    dataset = TensorDataset(states, targets)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    losses = []
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        
        for batch_states, batch_targets in dataloader:
            batch_states = batch_states.to(device, non_blocking=True)
            batch_targets = batch_targets.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            # Forward pass
            predictions = network(batch_states)
            
            # MSE loss on regrets
            loss = criterion(predictions, batch_targets)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        avg_loss = epoch_loss / n_batches
        losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")
    
    return network, losses


class MaskedMSELoss(nn.Module):
    """MSE loss that ignores entries where target == 0."""
    def forward(self, predictions, targets):
        mask = (targets != 0).float()
        squared_errors = ((predictions - targets) ** 2) * mask
        return squared_errors.sum() / mask.sum().clamp(min=1)



if __name__ == "__main__":
    # Quick test
    network = ValueNetwork()
    
    # Create dummy batch
    B = 4
    dummy_states = torch.zeros(B, TensorIndex.LENGTH, dtype=torch.long)
    
    output = network(dummy_states)
    print(f"Output shape: {output.shape}")  # Should be [4, NUM_MOVES]