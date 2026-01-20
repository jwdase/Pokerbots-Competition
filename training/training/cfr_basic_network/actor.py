"""

Current issue with transformer architecture is that it needs sequence of
states, thus we need to save each state in the tree. And a pointer to it's child
we will do this by using a tensor mapped with key -  state - key_of_parent will be
saved. We can then efficently sample those out for training.

"""

import random
from dataclasses import dataclass
from typing import List, Tuple, Optional
from collections.abc import Iterable
from network import ValueNetwork


import torch

# from network import ValueNetwork
from vector_state import (
    gen_root,
    is_terminal,
    make_move,
    get_valid_moves,
    get_current_player,
    get_key,
    state_to_string,
)

from config import NUM_MOVES, ALL_MOVES
from config import Moves
from config import TensorIndex

@dataclass
class Game_Node:
    value: Optional[float] = None
    state: Optional[torch.Tensor] = None
    policy: Optional[torch.Tensor] = None
    parent: Optional[int] = None
    children: Optional[List[Tuple[int, int]]] = None
    pending: Optional[int] = None
    traverser: Optional[int] = None


class Actor:
    def __init__(self, network, key=0, data_capacity=1_000_000, shared_memory=None, write_index=None, lock=None, worker_id=None):
        self.network = network
        self.data_capacity = data_capacity
        self.memory = torch.zeros((data_capacity, TensorIndex.LENGTH + NUM_MOVES))
        self.key = key

        # For Multi-Process, we need to create a shared memory pool
        self.shared_memory = shared_memory
        self.write_index = write_index
        self.lock = lock
        self.worker_id = worker_id

    def write_to_memory(self):
        """Write data tot he shared memory pool"""
        idx = self.key

        if idx + self.data_capacity < self.shared_memory.shape[0]:
            self.shared_memory[idx:idx + self.data_capacity] = self.memory

        return False

    def update_network(self, network):
        """Takes in a new network and updates current"""
        self.network = network

    def run_batch_data_gen(self, batch_size=5_000, error=20_000, debug=False):
        """ Main loop for data generation """

        nodes = {}          # Nodes put into dict lookup
        frontier = []       # List of keys to compute forward pass
        stack = []          # List of keys to parse

        # Setup the loop
        i = 0
        key = 0
        data_index = 0

        while key < self.data_capacity - error:
            # Collect Data: Get new nodes to compute forward pass
            frontier, key = self.collect_batch(nodes, stack, key, batch_size)

            # Perform Forward Pass: Get policy for each node
            self.run_inference(nodes, frontier)

            # Update values: Propogate values up the tree and selects actions for collect_batch to find
            key, data_index = self.propagate_values(nodes, key, stack, data_index)
            i += 1

            if i % 10 == 0:
                print(f"Iteration {i} has {len(nodes)} nodes, current entries are {data_index}")

        # Once we are done with 1 million traversals, we write to memory
        self.write_to_memory()

    def run_inference(self, nodes, frontier):
        """Batched forward pass with regret matching."""
        if not frontier:
            return
        
        states = torch.stack([nodes[k].state for k in frontier])
        
        with torch.no_grad():
            raw_regrets = self.network(states)  # [B, NUM_MOVES]
        
        for i, node_key in enumerate(frontier):
            node = nodes[node_key]
            valid_moves = get_valid_moves(node.state)
            
            # Build mask
            mask = torch.zeros(NUM_MOVES)
            for m in valid_moves:
                mask[m] = 1.0
            
            # Regret matching
            positive_regrets = torch.clamp(raw_regrets[i], min=0.0) * mask
            total = positive_regrets.sum()
            
            if total > 0:
                policy = positive_regrets / total
            else:
                policy = mask / mask.sum()
            
            # Store FULL tensor - easier for propagate_values
            node.policy = policy  # [NUM_MOVES] tensor
            node.valid_moves = valid_moves  # Save for apply_policy

    def apply_policy(self, node):
        """Sample action from policy tensor."""
        return random.choices(
            list(node.valid_moves), 
            weights=[node.policy[m].item() for m in node.valid_moves],
            k=1
        )[0]

    def collect_batch(self, nodes, stack, key, batch_size, debug=False):
        """
        We take in a the a stack which is a list of all the keys for the nodes
        that we need to traverse next. We then continue filling that stack untill
        we have achieved the batch size. Once we have achieved the batch size, we
        return the frontier and the new starting key.
        """
        frontier = [] # List of keys to compute forward pass

        # Fill a batch by traversing the frontier
        while len(frontier) < batch_size:

            # Spawn a new node for traversal, if under dict size limit
            if len(stack) == 0:
                key += 1
                traverser = random.randint(1, 2)
                current_node = Game_Node(state=gen_root(traverser, key), traverser=traverser)
                nodes[key] = current_node
                current_key = key

            # Get node from stack for traversal
            else:
                current_key = stack.pop()
                current_node = nodes[current_key]
                traverser = current_node.traverser

            if debug:
                print(state_to_string(current_node.state))

            # Get local values
            current_player = get_current_player(current_node.state)

            # If terminal node, then save value
            is_terminal_bool, reward, recipient = is_terminal(current_node.state)

            if is_terminal_bool is True:
                current_node.value = reward if recipient == traverser else -reward
                
                # Update parent to pend on one less
                parent_node = nodes.get(current_node.parent, None)
                if parent_node is not None:
                    parent_node.pending -= 1
                continue

            # If traverser node, then sample all actions
            if current_player == traverser:

                children = []
                for i_action in get_valid_moves(current_node.state):
                    key += 1

                    # Place new game in stack queue, their pendings will be 1 b/c only
                    # one child for non-traverser nodes
                    nodes[key] = Game_Node(
                        state=make_move(current_node.state, move=i_action, key=key),
                        parent=current_key,
                        traverser=traverser,
                    )

                    # Next key
                    stack.append(key)
                    children.append((i_action, key))

                nodes[current_key].children = children
                nodes[current_key].pending = len(children)

            # Regardless, add frontier to the forward pass queue
            frontier.append(current_key)
        
        return frontier, key

    def propagate_values(self, nodes, key, stack, data_index):
        """
        For nodes that either have no children because we needed the policy, or 
        have children that are all complete, we use the policy assigned in the forward
        pass to either sample an action and step forwards, or use the policy to calculate
        regret which is saved in "self.advantage_memory"
        """

        # Get parents, and assign all that have 0 children as ready
        ready = [
            (node_key, node)
            for node_key, node in nodes.items()
            if (node.pending == 0 or (node.children is None and node.policy is not None))
        ]

        while ready:
            node_key, node = ready.pop()

            # If not traversor, sample action, then step forwards
            current_player = get_current_player(node.state)

            if current_player != node.traverser:

                # Option 1: Child has been asigned a value
                if node.children is not None:
                    _, child_key = node.children[0]
                    node.value = nodes[child_key].value

                    # Root check, if not root, then add parent to ready list
                    if node.parent is not None:
                        parent_node = nodes[node.parent]
                        parent_node.pending -= 1

                        if parent_node.pending == 0:
                            ready.append((node.parent, parent_node))

                    # Delete
                    del nodes[child_key]

                    # If root, add to array and remove
                    if node.parent is None:
                        del nodes[node_key]

                    # Mark as processed so we don't process again
                    node.pending = None
    
                    continue

                
                # Option 2: Sample out action, and make move
                key += 1
                i_action = self.apply_policy(node)
                nodes[key] = Game_Node(
                    state=make_move(node.state, move=i_action, key=key),
                    parent=node_key,
                    traverser=node.traverser
                    )
                
                # Save as children and add to stack
                node.children = [(i_action, key)]
                node.pending = 1
                stack.append(key)

            # If traversor, solve for regret
            else:
                node_val = 0
                values = torch.zeros(NUM_MOVES)

                # Updates regrets by assigning them
                for i_action, child_key in node.children:
                    prob = node.policy[i_action].item()  # Get correct probability!
                    node_val += prob * nodes[child_key].value
                    values[i_action] = nodes[child_key].value
                    del nodes[child_key]
                
                # Add to memory, increase data index
                self.memory[data_index, :TensorIndex.LENGTH] = node.state
                self.memory[data_index, TensorIndex.LENGTH:] = torch.clamp(values - node_val, min=0.0)
                data_index += 1

                # Assign value and mark as processed
                node.value = node_val
                node.pending = None

                # If no parent, then root
                if node.parent is None:
                    del nodes[node_key]
                    continue
                
                parent = nodes[node.parent]
                parent.pending -= 1

                # If parent is now ready, add to ready list
                if parent.pending == 0:
                    ready.append((node.parent, parent))

        return key, data_index


    def traverse_dfs(self, debug):
        """
        Game State DFS Traversal 
        Starts from one node
        
        """

        # Create an initial state, fill queue
        key = 1
        traverser = random.randint(1, 2)
        state = gen_root(traverser, key)

        stack = [(state, False)]

        # Reference Values
        value: Dict[int, float] = {}
        children_dict: Dict[int, Tuple[Policy, Key]] = {}

        while stack:
            # Remove last element from queue
            current_node, done = stack.pop()

            if debug:
                print(state_to_string(current_node))

            # Get values for pass
            current_player = get_current_player(current_node)
            current_key = get_key(current_node)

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

                    # Updates regrets
                    for i_action, prob, child_key in zip(
                        ALL_MOVES, *children_dict[current_key]
                    ):
                        if child_key == 0:
                            continue

                        # Otherwise assign values for children
                        node_val += prob * value[child_key]
                        values[i_action] = value[child_key]

                    self.advantage_memory.append(
                        (current_node, torch.clamp(values - node_val, min=0.0))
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
                pi = self.regret_matching(current_node, get_valid_moves(current_node))

                # Choice 1: Sample all actions
                if current_player == traverser:

                    # Setup key reference
                    key_ref = [0] * NUM_MOVES

                    # Sample All Actions
                    for i_action, prob in zip(ALL_MOVES, pi):

                        # Ignore the non-valid moves
                        if prob == 0:
                            continue

                        key += 1
                        # Make new Game, add to stack, update reference
                        new_game = make_move(current_node, i_action, key)
                        stack.append((new_game, False))
                        key_ref[i_action] = key

                    children_dict[current_key] = (pi, key_ref)

                # Choice 2: Just use one action sampled
                else:
                    # Get action index
                    i_action = self.sample_action(pi)

                    # Make a new Game, add to stack, update children
                    key += 1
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
        """Samples action from policy network"""
        return random.choices(list(range(NUM_MOVES)), weights=(policy.tolist()))[0]


if __name__ == "__main__":
    network = ValueNetwork()
    actor1 = Actor(network)

    # actor1.traverse_dfs(False)
    result = actor1.run_batch_data_gen(batch_size=500, debug=False)

    print("Done with with debug")
