import random
from dataclasses import dataclass
from typing import List, Tuple

import torch

# from network import ValueNetwork
from vector_state import gen_root, is_terminal, make_move, get_valid_moves, update_key, get_current_player, get_key, state_to_string

from config import NUM_MOVES, ALL_MOVES
from config import Moves

class Actor:
    def __init__(self, network):
        self.network = network
        self.advantage_memory = [] # Filled with (game-vec, action, reward)

    def update_network(self, network):
        """Takes in a new network and updates current"""
        self.network = network

    def run_batch_data_gen(self, iterations, batch_size=5_000, debug=False):

        # Defaults for generation
        key, value, children_dict, traverser, stack, roots, debug = None, None, None, None, None, False

        while i < iterations:
            # Generate Data
            if len(frontier) < batch_size:
                frontier, key, value, children_dict, traverser, stack, debug = self.collect_frontier_batch(
                    batch_size=batch_size, key=key, value=value, frontier=frontier, children_dict=children_dict, traverser=traverser, stack=stack, debug=debug
                )

            # Forward Pass on Policy
            policy_dict = run_inference(frontier)

            # Need to compute regrets over DFS graph
            value, children_dict, policy_dict, key, roots = calc_regrets(
                value, children_dict, policy_dict, key, roots
            )
            i+=1

    def run_inference(self, frontier):
        """Runs the forward pass on data"""
        raise NotImplementedError

    def calc_regrets(self, value, children_dict, policy_dict, key, roots):
        """ Uses a DFS to fill the regret values """
        # Denotes values that we need to figure out in the future 
        frontier = []

        # DFS does value update
        for root in roots:
            sub_stack = [root, False]

            while len(sub_stack) > 0:
                current_key, done = sub_stack.pop()
                children = children_dict.get(current_key, None)

                # If done, perform regret calculation
                if done:
                    node_val = 0
                    values = torch.zeros(NUM_MOVES)

                    # Updates regrets
                    for i_action, prob, child_key in zip(ALL_MOVES, *children_dict[current_key]):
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

                # Get children: None denotes it is a trainer Node
                elif children == None:
                    # Make a move and increment key
                    key += 1
                    new_game_sample_all = make_move(current_node, i_action, key)
                    children_dict[current_key] = key
                    frontier.append(new_game_sample_all)

                    # Save key for reference, need to generate all states we can walk into
                    new_game_sample_key = key
                    key_ref = [0] * NUM_MOVES

                    for i_action in get_valid_moves(new_game_sample_all):
                        key += 1

                        # Places new game in move query and saves keys
                        new_game = make_move(new_game_sample_all, i_action, key)
                        frontier.append(new_game)
                        key_ref[i_action] = key

                    children_dict[new_game_sample_key] =  key_ref

                # Singular child means propogate value of child
                elif isinstance(children, int):
                    if children in value:
                        value[current_key] = value[children]
                    else:
                        sub_stack.append((children, False))

                # Multiple children, check all of them
                else:
                    # Loop over and apply stack consolidation
                    done = True
                    for child in children:
                        # If child in value ignore
                        if child in value:
                            continue

                        # If child no value traverse that one
                        sub_stack.append((child, False))
                        done = False

                    # If done can revisit for value consolidation
                    if done:
                        sub_stack.append((current_key, True))

        return value, children_dict, policy_dict, key, roots

    def collect_frontier_batch(self, batch_size=5_000, frontier=None, key=None, value=None, children_dict=None, traverser=None, stack=None, roots=None, debug=False):
        """DFS to find the frontier of all states for forward pass"""

        # Stack and values for forward pass
        stack = [] if stack is None else stack
        frontier = [] if frontier is None else frontier
        roots = [] if roots is None else roots

        # Saved values being calculated
        value : Dict[int, float] = {} if value is None else value
        children_dict : Dict[int, Key] = {} if children_dict is None else children_dict

        # Defaults for BFS traversal
        key = -1 if key is None else key
        traverser = traverser

        # Fill a batch by traversing the frontier
        while len(frontier) < batch_size:

            # Get node for traversal
            if len(stack) == 0:
                key += 1
                traverser = random.randint(1, 2)
                current_node = gen_root(traverser, key)
                roots.append(key)
            else:
                current_node = stack.pop()

            if debug:
                print(state_to_string(current_node))

            # Get local values
            current_player = get_current_player(current_node)
            current_key = get_key(current_node)

            # Option 1: terminal nodes and place value in values
            is_terminal_bool, reward, recipient = is_terminal(current_node)

            if is_terminal_bool is True:
                value[current_key] = reward if recipient == traverser else -reward
                continue 
            
            # Option 2: Explore all nodes if traversal node
            elif current_player == traverser:
                # Say state is done
                frontier.append(current_node)

                # Add children to exploration
                key_ref = [0] * NUM_MOVES

                for i_action in get_valid_moves(current_node):
                    key += 1

                    # Place new game in stack queue
                    new_game = make_move(current_node, i_action, key)
                    stack.append(new_game)
                    key_ref[i_action] = key

                children_dict[current_key] = key_ref

            # Option 3: Need policy to random sample
            else:
                frontier.append(current_node)

        return frontier, key, value, children_dict, traverser, stack, roots, debug

    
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
                    for i_action, prob, child_key in zip(ALL_MOVES, *children_dict[current_key]):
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
        """ Samples action from policy network """
        return random.choices(list(range(NUM_MOVES)), weights=(policy.tolist()))[0]


if __name__ == "__main__":
    actor1 = Actor(None)

    
    # actor1.traverse_dfs(False)
    result = actor1.collect_frontier_batch(debug=False)
    print(len(result[0]))

    print('Done with with debug')
