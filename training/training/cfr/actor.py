import random
from dataclasses import dataclass
from typing import List, Tuple
from collections.abc import Iterable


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
        """

        Main loop for data generation. Main idea is that we use a DFS to explore
        the states we need to query. Once these are explored, we then do a forward pass
        on them. After that forward pass, we use the policy to begin to fill in regrets
        inside of calc regrets

        Key: Contains a key for each state
        Value : Dict[Key : Value] indexed by key and you get value of node
        Children : Dict[Key : Tensor] tells which children you have
        Traverser : Last know traverser for a node
        Stack : Nodes to continue traversin
        Roots : Keys for nodes that begin game state
        Policy : Dict[Key : Policy]

        """

        # Defaults for generation
        key, value, children_dict, traverser, stack, roots, debug = None, None, None, None, None, None, False
        policy = None

        # Setup the loop
        i = 0
        frontier = {}

        while i < iterations:
            # Generate Data
            if len(frontier) < batch_size:
                frontier, key, value, children_dict, traverser, stack, roots, debug = self.collect_frontier_batch(
                    batch_size=batch_size, key=key, value=value, frontier=frontier, children_dict=children_dict, traverser=traverser, stack=stack, debug=debug
                )
            print(f'Complete 1: {i}')

            # Forward Pass on Policy
            policy = self.run_inference(frontier, policy)
            print(f'Complete 2: {i}')

            # Need to compute regrets over DFS graph
            value, children_dict, policy, key, roots = self.calc_regrets(
                value=value, frontier=frontier, children_dict=children_dict, policy_dict=policy, key=key, roots=roots
            )
            print(f'Complete 3: {i}')

            i+=1

    def run_inference(self, frontier, policy=None):
        """Runs the forward pass on data"""

        policy = {} if policy is None else policy

        for key, sample in frontier.items():
            # Get total moves
            moves = get_valid_moves(sample)
            pi = torch.zeros(NUM_MOVES)

            for move in moves:
                pi[move] = random.random()

            policy[key] = (pi / pi.sum())

        return policy


    def dfs_preorder(self, graph, root, value, policy):
        order = []
        stack = [root]

        while stack:
            node = stack.pop()
            # Neglect all with pre-assigned values
            if node in value or node not in policy:
                continue
            order.append(node)
            # Reverse so left-most child is visited first
            children = graph.get(node, [])
            if isinstance(children, int):
                children = [children]
            for child in reversed(children):
                if not child or child == node:
                    continue
                stack.append(child)

        return order

    def apply_policy(self, policy):
        return random.choices(list(range(NUM_MOVES)), weights=policy)[0]

    def calc_regrets(self, value, frontier, children_dict, policy_dict, key, roots):
        """
        Once a forward pass has been completed, we use this code to update regrets
        in our network and further sample. Reference run_batch_data_gen to get an
        idea about what the variables are

        If a node has no children, it is a Decision Node, and we use the policy calculated
        from the forward pass to sample a move (Call it Node Future-1). Then we go through all 
        potential moves we can take from (Future-1) add them to our frontier for next frontier pass

        If a node has children, we check if it's children are complete, if complete we merge the node, 
        otherwise we do not and continue to wait untill that node is complete
        """

        # Denotes Completed roots
        completed = []

        # DFS does value update
        for root in roots:
            # Perform a DFS to merge values
            for node_key in self.dfs_preorder(children_dict, root, value, policy_dict):
                # Get constants for our node
                children = children_dict.get(node_key, None)

                current_node = frontier[node_key]
                
                # If no children, then apply pi and perform sampling from there
                if children is None:
                    key += 1

                    # Sample our action, and make move
                    i_action = self.apply_policy(policy_dict[node_key])
                    sample_from_all = make_move(current_node, i_action, key)
                    children_dict[node_key] = [key]
                    frontier[key] = sample_from_all

                    # Generate all samples from next node
                    new_game_key = key
                    key_ref = [0] * NUM_MOVES

                    for i_action in get_valid_moves(sample_from_all):
                        key += 1

                        # Places new game in move query and saves keys
                        new_game = make_move(sample_from_all, i_action, key)
                        frontier[key] = new_game
                        key_ref[i_action] = key

                    children_dict[new_game_key] = key_ref

                # If children, then check if all has values, if true perform regret
                else:
                    children_done = True

                    for child in children:
                        if child == 0:
                            continue
                        if child not in value:
                            children_done = False
                            break
                    
                    # Perform regret calculation
                    if children_done:
                        node_val = 0
                        values = torch.zeros(NUM_MOVES)

                        # Updates regrets
                        for i_action, prob, child_key in zip(
                            ALL_MOVES, policy_dict[node_key], children_dict[node_key]
                        ):
                            if child_key == 0:
                                continue

                            # Otherwise assign values for children
                            node_val += (prob * value[child_key])
                            values[i_action] = value[child_key]

                        self.advantage_memory.append(
                            (current_node, torch.clamp(values - node_val, min=0.))
                        )

                        # Store this node's value for parent
                        value[node_key] = node_val
                        if node_key == root:
                            completed.append(root)

        # Remove completed roots
        for root in completed:
            roots.remove(root)

        return value, children_dict, policy_dict, key, roots

    def collect_frontier_batch(self, batch_size=5_000, frontier=None, key=None, value=None, children_dict=None, traverser=None, stack=None, roots=None, debug=False):
        """

        This code uses a DFS to collect the frontier to run a forward pass on
        and then calculate the regret of in calc_regrets. Look at run_batch_data_gen
        to get information about what all the attributes are and do

        It begins by generating a random node, it then checks if that node is terminal,
        if terminal it adds it to the value dict. If not it adds our node to the forward
        pass queue (frontier).

        If our node is a traversor node - it has the same current player as a traverser,
        then it samples all the available actions from that node. It generates those states,
        assignes a key and creates a reference from our node to it's children. 

        If our node is NOT a traversor node - it does nothing and doesn't look at it's 
        next path. 

        """

        # Stack and values for forward pass
        stack = [] if stack is None else stack
        frontier = {} if frontier is None else frontier
        roots = [] if roots is None else roots

        # Saved values being calculated
        value : Dict[int, float] = {} if value is None else value
        children_dict : Dict[int, Key] = {} if children_dict is None else children_dict

        # Defaults for BFS traversal
        key = 0 if key is None else key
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

            # If terminal node, then save value
            is_terminal_bool, reward, recipient = is_terminal(current_node)

            if is_terminal_bool is True:
                value[current_key] = reward if recipient == traverser else -reward
                continue 
            
            # If non-terminal add to queue for forward pass
            frontier[current_key] = current_node
            
            # If traverser node, then sample all actions
            if current_player == traverser:                

                # Add children to exploration
                key_ref = [0] * NUM_MOVES

                for i_action in get_valid_moves(current_node):
                    key += 1

                    # Place new game in stack queue
                    new_game = make_move(current_node, i_action, key)
                    stack.append(new_game)
                    key_ref[i_action] = key

                children_dict[current_key] = key_ref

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
    result = actor1.run_batch_data_gen(10, batch_size=200, debug=False)

    print('Done with with debug')
