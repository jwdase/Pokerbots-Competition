import random
from dataclasses import dataclass
from typing import List, Tuple

import torch

# from network import ValueNetwork
from vector_state import gen_root, is_terminal, make_move, get_valid_moves, update_key, get_current_player, get_key, state_to_string

from config import NUM_MOVES
from config import Moves

@dataclass
class NodeRec:
    probs : torch.Tensor
    children : List

class Actor:
    def __init__(self, network):
        self.network = network
        self.advantage_memory = [] # Filled with (game-vec, action, reward)

    def update_network(self, network):
        """Takes in a new network and updates current"""
        self.network = network

    def traverse_dfs(self, debug):
        """Same code as traverse just dfs"""

        # Create an initial state, fill queue
        key = 1
        traverser = random.randint(1, 2)
        state = gen_root(traverser, key)

        stack = [(state, False)]

        # Reference Values
        value : Dict[int, float] = {}
        children_dict : Dict[int, Tuple[Policy, Key]] = {}

        while stack:
            # Remove last element from queue
            current_node, done = stack.pop()

            # Get values for pass
            current_player = get_current_player(current_node)
            current_key = get_key(current_node)

            # Move for debugging start
            if debug:
                print(state_to_string(current_node))

            # Option 1: terminal node and do not get children
            is_terminal_bool, reward, recipient = is_terminal(current_node)

            if is_terminal_bool is True:
                value[current_key] = reward if recipient == traverser else -reward
                continue

            # Option 2: Done, we can pass in all children values
            if done:
                # Update regrets using values from children
                if current_player == traverser:
                    node_val = 0
                    values = torch.zeros(NUM_MOVES)

                    # Put in vector: 
                    # i_action : index of actions
                    # child_key : child referenced from action
                    # prob : prob of that child key
                    for i_action, (prob, child_key) in enumerate(zip(children_dict[current_key][0], children_dict[current_key][1])):
                        # If no pointer then this was not a path explored
                        if child_key == 0:
                            continue

                        # Otherwise assign values for children
                        node_val += (prob * value[child_key])
                        values[i_action] = value[child_key]

                    self.advantage_memory.append(
                        (current_node, torch.clamp(values - node_val, min=0.))
                    )

                    # Store this node's value for parent
                    value[current_key] = node_val

                # For Non-Traverser backprop values
                else:
                    # Passes Child Value Up
                    _, child_key = children_dict[current_key]
                    value[current_key] = value[child_key]

            # Option 3: Explore the neighbors of the node
            else:
                stack.append((current_node, True))

                # New key, and sample policy
                key += 1
                pi = self.regret_matching(current_node, get_valid_moves(current_node))

                # If traversing player == current, sample all actions
                if current_player == traverser:
                    
                    # Setup key reference
                    key_ref = [0] * NUM_MOVES

                    # Sample All Actions
                    for i_action, prob in enumerate(pi):

                        # Ignore the non-valid moves
                        if prob == 0:
                            continue
                        
                        # Make new Game, add to stack, update reference
                        new_game = make_move(current_node, i_action, key)
                        stack.append((new_game, False))
                        key_ref[i_action] = key
                        key += 1

                    children_dict[current_key] = (pi, key_ref)
                
                # If non traversing player just use one action sampled
                else:
                    # Get action index
                    i_action = self.sample_action(pi)

                    # Make a new Game, add to stack, update children
                    new_game = make_move(current_node, i_action, key)
                    stack.append((new_game, False))
                    children_dict[current_key] = (None, key)

                    
    def regret_matching(self, game_state, possible_moves):
        """ 
        Get's regrets from network and returns actions with proboabilities

        Returns a tensor with probabilities for each move; 0 denots no prob
        """
        total_moves = len(possible_moves)
        moves = torch.zeros(NUM_MOVES)

        for i in range(NUM_MOVES):
            if i in possible_moves:
                moves[i] = 1 / total_moves

        return moves


    def sample_action(self, policy):
        """ Samples action from policy network """
        return random.choices(list(range(NUM_MOVES)), weights=(policy.tolist()))[0]


if __name__ == "__main__":
    actor1 = Actor(None)

    
    actor1.traverse_dfs(False)

    print('Done with with debug')
