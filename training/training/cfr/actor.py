import random

from state import GameState
from network import ValueNetwork

from config import ACT_TO_INDEX, MOVES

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
        key = 0
        traverser = random.randint(1, 2)
        state = GameState(traverser, key)
        stack = [(state, False)]
        value = {}

        while stack:
            # Remove last element from queue
            current_node, done = stack.pop()
            
            # Move for debugging start
            if debug:
                print(current_node)

            # Option 1: terminal node and do not get children
            is_terminal, reward, recipient = current_node.is_terminal()

            if is_terminal is True:
                value[current_node.key] = reward if recipient == traverser else -reward
                continue

            # Option 2: Done, we can pass in all children values
            if done:
                # Update regrets using values from children
                if current_node.current_player == traverser:
                    game_vec = current_node.to_tensor()

                    node_val = 0
                    values = [0] * len(MOVES)

                    # Put in vector
                    for action, (prob, child_key) in current_node.probs.items():
                        node_val += (prob * value[child_key])
                        values[ACT_TO_INDEX[action]] = value[child_key]

                    self.advantage_memory.append(
                        (game_vec, [max(0, val - node_val) for val in values])
                    )
                    # Store this node's value for parent
                    value[current_node.key] = node_val
                
                # For non-traverser, just propagate child value
                else:
                    # Should have exactly one child tracked
                    if current_node.probs:
                        _, child_key = list(current_node.probs.values())[0]
                        value[current_node.key] = value[child_key]

            # Option 3: Explore the neighbors of the node
            else:
                stack.append((current_node, True))

                # If traversing player == current, sample all actions
                if current_node.current_player == traverser:
                    pi = self.regret_matching(current_node.to_tensor(), current_node.get_valid_moves())

                    # Sample All Actions
                    for action, prob in pi.items():
                        key += 1
                        new_game = current_node.make_move(action)
                        new_game.key = key

                        # Add child to stack
                        stack.append((new_game, False))

                        # Update children
                        current_node.probs[action] = (prob, key)
                
                # If non traversing player just use one action sampled
                else:
                    action = self.sample_action(self.regret_matching(current_node.to_tensor(), current_node.get_valid_moves()))
                    key += 1
                    new_game = current_node.make_move(action)
                    new_game.key = key

                    stack.append((new_game, False))

                    # Save value for back propogation
                    current_node.probs[action] = (1.0, key)
                    
    def regret_matching(self, game_state, possible_moves):
        """ 
        Get's regrets from network and returns actions with proboabilities

        Returns a dict w/ move and probability
        """

        # Get Moves
        regrets = self.network.get_regrets(game_state)
        moves = {move : regrets[move] for move in possible_moves}

        # Get total of working moves
        total = sum(max(val, 0) for val in list(moves.values()))

        if total == 0:
            return {move: 1 / len(possible_moves) for move in possible_moves}

        return {move : max(val, 0) / total for move, val in moves.items()}

    def sample_action(self, policy):
        """ Samples action from policy network """
        return random.choices(list(policy.keys()), weights=(list(policy.values())))[0]


if __name__ == "__main__":
    actor1 = Actor(ValueNetwork())

    
    actor1.traverse_dfs(True)


    print('Done with with debug')