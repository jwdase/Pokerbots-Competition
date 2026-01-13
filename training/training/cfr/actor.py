import random

from state import GameState
from network import ValueNetwork

class Actor:
    def __init__(self, network):
        self.network = network
        self.advantage_memory = [] # Filled with (game-vec, action, reward)

    def update_network(self, network):
        """Takes in a new network and updates current"""
        self.network = network

    def cfr_from_root(self, debug=False):
        """ Sets up sampling for start of game - 1 refers to self """
        start = random.randint(1, 2)
        game = GameState(start)

        return self.traverse(game, start, debug)

    def traverse(self, game_state, traversing_player, debug):
        """ Runs the cfr training loop returns the utility of the state"""
        if debug:
            print(game_state)

        is_terminal, reward, recipient = game_state.is_terminal()

        if is_terminal is True:
            return reward if recipient == traversing_player else -reward

        # Update current state
        possible_moves = game_state.get_valid_moves()
        current_player = game_state.current_player

        # Exploratory on actions
        if current_player == traversing_player:
            x = []
            pi = self.regret_matching(game_state.to_tensor(), possible_moves)

            # Travel down all nodes
            node_value = 0
            for action, prob in pi.items():
                value = self.traverse(
                    game_state.make_move(action), traversing_player, debug
                    )

                x.append((action, value))
                node_value += value * prob 

            game_vec = game_state.to_tensor()

            # Save data
            for action, val in x:
                self.advantage_memory.append(
                    (game_vec, action, val - node_value)
                )
            
            # To be passed back up
            return node_value

        # MC Sampling for other players actions
        else:
            pi = self.regret_matching(game_state.to_tensor(), possible_moves)
            action = self.sample_action(pi)

            return self.traverse(game_state.make_move(action), traversing_player, debug)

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
    actor1.cfr_from_root(debug=True)

    print('Done with with debug')

