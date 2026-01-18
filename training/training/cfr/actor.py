import random
from dataclasses import dataclass
from typing import List, Tuple, Optional
from collections.abc import Iterable


import torch

# from network import ValueNetwork
from vector_state import (
    gen_root,
    is_terminal,
    make_move,
    get_valid_moves,
    update_key,
    get_current_player,
    get_key,
    state_to_string,
)

from config import NUM_MOVES, ALL_MOVES
from config import Moves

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
    def __init__(self, network):
        self.network = network
        self.advantage_memory = []  # Filled with (game-vec, action, reward)

    def update_network(self, network):
        """Takes in a new network and updates current"""
        self.network = network

    def run_batch_data_gen(self, iterations, batch_size=5_000, debug=False):
        """ Main loop for data generation """

        frontier = []       # List of keys to compute forward pass
        nodes = {}          # Nodes put into dict lookup
        stack = []          # List of keys to parse
        key = 0

        # Setup the loop
        i = 0
        traverser = None

        while i < iterations:
            # Collect Data
            if len(frontier) < batch_size:
                self.collect_batch(frontier, nodes, stack, key, batch_size)

            # Perform Forward Pass
            policy_dict = self.run_inference(nodes, frontier)

            # Update values
            self.propagate_values(nodes, key, stack)
            i += 1

    def run_inference(self, nodes, frontier):
        """Runs the forward pass on data"""

        for node_key in frontier:
            current_node = nodes[node_key]
            moves = get_valid_moves(current_node.state)

            current_node.policy = [1 / len(moves) for move in moves]
            
        return None

    def apply_policy(self, key):
        return random.choice(nodes[key].children)[0]

    def propagate_values(self, nodes, key, stack):
        """Fills in values for which policy is complete on"""

        # Get parents, and assign all that have 0 children as ready
        ready = [(node_key, node) for node_key, node in nodes.items() if node.pending == 0]

        while ready:
            node_key, node = ready.pop()

            # Skip if policy not computed yet
            if node.policy is None: continue

            # If not traversor, sample action, then step forwards
            if get_current_player(node.state) != node.traverser:
                key += 1

                # Sample out action, and make move
                i_action = self.apply_policy(node.policy)
                next_node = Game_Node(
                    state=make_move(node.state, i_action, key),
                    parent=node_key,
                    traverser=node.traverser
                    )
                
                # Save as children and add to stack
                node.children = [(i_action, key)]
                stack.append(key)

            # If traversor, solve for regret
            else:
                node_val = 0
                values = torch.zeros(NUM_MOVES)

                # Updates regrets by assigning them
                for prob, (i_action, child_key) in zip(node.policy, node.children):
                    node_val += prob * nodes[child_key].value
                    values[i_action] = nodes[child_key].value

                self.advantage_memory.append(
                    (node, torch.clamp(values - node_val, min=0.0))
                )

                # Store this node's value and notify parent
                node.value = node_val
                nodes[node.parent].pending -= 1

        return key

    def collect_batch(self, frontier, nodes, stack, key, batch_size, debug=False):
        """
        Code to collect new nodes
        """

        # Fill a batch by traversing the frontier
        while len(frontier) < batch_size:

            # Get node for traversal
            if len(stack) == 0:
                key += 1
                traverser = random.randint(1, 2)
                current_node = Game_Node(state=gen_root(traverser, key), traverser=traverser)
                nodes[key] = current_node
                current_key = key
            else:
                current_key = stack.pop()
                current_node = nodes[current_key]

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

            # If non-terminal add to queue for forward pass
            frontier.append(current_key)

            # If traverser node, then sample all actions
            if current_player == traverser:

                children = []
                for i_action in get_valid_moves(current_node.state):
                    key += 1

                    # Place new game in stack queue
                    nodes[key] = Game_Node(
                        state=make_move(current_node.state, i_action, key),
                        parent=current_key,
                        traverser=traverser
                    )

                    # Next key
                    stack.append(key)
                    children.append((i_action, key))

                nodes[current_key].children = children
                nodes[current_key].pending = len(children)
        
        return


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
    actor1 = Actor(None)

    # actor1.traverse_dfs(False)
    result = actor1.run_batch_data_gen(500, batch_size=100, debug=False)

    print("Done with with debug")
