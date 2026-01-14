"""Training the network."""
import random

from network import ValueNetwork
from actor import Actor

import torch

from config import MOVES


class Training:
    def __init__(self, actor):
        self.actor = actor

    def batch(self, batch_size):
        """Batches the advantage memory into a list of games."""

        batches = []
        for start in range(0, len(self.actor.advantage_memory), batch_size):
            batch = self.actor.advantage_memory[start : start + batch_size]
            
            # Only want complete batches
            if len(batch) < batch_size:
                continue
            
            hole_cards = []
            board_cards = []
            pot_info = []
            pos_info = []
            bet_occured = []
            regrets = []

            # Gather All Data
            for game_state, regret in batch:
                (hole_card, board_card, pot_inf, pos_inf, bet_occ) = tuple(game_state.values())

                hole_cards.append(hole_card)
                board_cards.append(board_card)
                pot_info.append(pot_inf)
                pos_info.append(pos_inf)
                bet_occured.append(bet_occ)
                regrets.append(torch.tensor(regret))

            # Stack all these tensors along batch
            tensors = [torch.stack(hole_cards).flatten(1), torch.stack(board_cards).flatten(1), torch.stack(pot_info), torch.stack(pos_info), torch.stack(bet_occured), torch.stack(regrets)]

            batches.append(torch.hstack(tensors).shape)

        return batches

    def run_actor(self, iterations):
        """Runs the actor for a given number of iterations."""
        for _ in range(iterations):
            self.actor.traverse_dfs(False)

if __name__ == "__main__":
    actor = Actor(ValueNetwork())
    training = Training(actor)
    training.run_actor(100)
