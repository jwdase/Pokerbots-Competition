"""
Game State Code

Moves:
    1. CHECK
    2. CALL
    3. FOLD
    4. RAISE
    5. REVEAL

Expressiveness Limitations:
    1. RAISE is only one value and it is constant
"""

import random
import copy

import torch

from ranking import best_holdem_hand_from_hole3_and_board
from config import CARDS, RANK_TO_INT, SUIT_TO_INT

RAISE_AMOUNT = 100


class Street:
    """Represents Progression State"""
    PREFLOP = 0
    FLOP = 1
    POSTFLOP = 2
    TURN = 3
    RIVER = 4


class GameState:
    """Represents Each Game State"""

    def __init__(self, start, key=None):
        # Card information
        cards = random.sample(CARDS, 10)
        self.p1_hole, self.p2_hole, self.board = cards[0:3], cards[3:6], cards[6:]
        self.board_visable = tuple()
        self.dealer = start

        # Game State Information
        self.street = Street.PREFLOP
        self.history = tuple()
        self.current_player = start

        # Key for hast-table
        self.key = key
        self.probs = {}

        if start == 1:
            self.pip = {1: 1, 2: 2}
            self.stack = {1: 399, 2: 398}
        else:
            self.pip = {1: 2, 2: 1}
            self.stack = {1: 398, 2: 399}

    def clone(self):
        """Cheap copy of the current state (no deepcopy, no re-deal)."""
        new_state = object.__new__(GameState)  # bypass __init__

        # Card information (copy containers)
        new_state.p1_hole = list(self.p1_hole)          # list because you pop() in update_card
        new_state.p2_hole = list(self.p2_hole)
        new_state.board = tuple(self.board)             # you slice, so tuple is fine
        new_state.board_visable = tuple(self.board_visable)

        # Game state
        new_state.dealer = self.dealer
        new_state.street = self.street
        new_state.history = tuple(self.history)
        new_state.current_player = self.current_player

        # Hash / misc
        new_state.key = self.key
        new_state.probs = {}  # reset cache like you do in make_move()

        # Money state (copy dicts)
        new_state.pip = dict(self.pip)
        new_state.stack = dict(self.stack)

        return new_state


    @property
    def pot(self):
        """Total of pot"""
        return sum(list(self.pip.values()))

    def winner_showdown(self):
        """Returns winner: 1, 2, or 0 for tie."""
        p1_rank, p2_rank = best_holdem_hand_from_hole3_and_board(self)

        if p1_rank > p2_rank:
            return 1
        if p2_rank > p1_rank:
            return 2
        return 0

    def betting_round_complete(self):
        """Returns True if a betting round has completed, returns False if continuing"""
        if not self.history:
            return False

        # Round ends by call
        last = self.history[-1]
        if last in {"CALL", "FOLD"}:
            return True

        # Double Check Completion
        if len(self.history) >= 2:
            a = self.history[-2]
            b = self.history[-1]

            if a == "CHECK" and b == "CHECK":
                return True

        # Edge case where dealer CALLS at PREFLOP, allows opponent to bet
        if self.street == Street.PREFLOP and self.history == ("CALL", "CHECK"):
            return True

        return False

    def is_terminal(self):
        """Checks whether a state is terminal, returns True, pot, winner"""

        # Returns values for folding logic
        if self.history and self.history[-1] == "FOLD":
            winner = 2 if self.current_player == 1 else 1
            return True, self.pot, winner

        # Returns values for showdown logic
        if self.street == Street.RIVER and self.betting_round_complete():
            winner = self.winner_showdown()
            if winner == 1:
                return True, self.pot, 1
            if winner == 2:
                return True, self.pot, 2
            return True, self.pot, 0

        # Return nothing if not terminal
        return (False, None, None)

    def make_move(self, move):
        """
        Code to make a new move, returns a new state

        Args: [CALL, RAISE, CHECK, FOLD, REVEAL_0, REVEAL_1, REVEAL_2]
        Returns: New state

        Creates a new_state with move applied and updates internal
        variables so it correctly describes the new state
        """

        assert move in self.get_valid_moves(), f"Move: {move} is not Valid"

        # Copy and update state for new player
        new_state = self.clone()
        new_state.current_player = 3 - new_state.current_player
        new_state.history += (move,)
        new_state.probs = {}

        if move in ("CALL", "RAISE"):
            new_state.handle_raise_check(move, self.current_player)

        # Edge case where dealer CALLS at PREFLOP, allows opponent to bet
        if (
            new_state.street == Street.PREFLOP
            and len(new_state.history) == 1
            and move == "CALL"
            and self.dealer == self.current_player
        ):
            return new_state

        # Betting before FLOP
        if new_state.street == Street.PREFLOP:
            # If betting complete reveal next card in new state
            if new_state.betting_round_complete():
                new_state.board_visable = self.board[:2]
                new_state.board = self.board[2:]
                new_state.street = Street.FLOP
                new_state.current_player = 3 - self.dealer

            return new_state

        # Revealing the FLOP
        if new_state.street == Street.FLOP:
            new_state.update_card(move, self.current_player)

            if len(new_state.board_visable) == 4:
                new_state.street = Street.POSTFLOP

            return new_state

        # Betting rounds post flop
        if new_state.street in [Street.POSTFLOP, Street.TURN]:
            # Reveals the next card when betting round is complete
            if new_state.betting_round_complete():
                new_state.board_visable += (self.board[0],)
                new_state.board = self.board[1:]
                new_state.street = self.street + 1

            # Continues betting round untill complete
            return new_state

        # Betting round continues until terminal call
        if new_state.street == Street.RIVER:
            return new_state

        raise AssertionError

    def handle_raise_check(self, move, player):
        """Correctly updates players account when betting"""
        opp = 3 - player

        if move == "CALL":
            amount = self.pip[opp] - self.pip[player]
            self.stack[player] -= amount
            self.pip[player] += amount

        elif move == "RAISE":
            self.stack[player] -= RAISE_AMOUNT
            self.pip[player] += RAISE_AMOUNT

    def update_card(self, move, player):
        """Removes cards from player holes and makes public"""
        if player == 1:
            self.board_visable += (self.p1_hole.pop(int(move.split("_")[1])),)
        else:
            self.board_visable += (self.p2_hole.pop(int(move.split("_")[1])),)

    def get_valid_moves(self):
        """Returns a list of valid moves for our state"""

        # Reveals cards when at FLOP state
        if self.street == Street.FLOP:
            return ("REVEAL_0", "REVEAL_1", "REVEAL_2")

        # Get pot contribution
        my_pip, opp_pip, my_stack = (
            self.pip[self.current_player],
            self.pip[3 - self.current_player],
            self.stack[self.current_player],
        )

        # Can Fold, Call or Raise if we are behind in betting
        if opp_pip - my_pip > 0 and my_stack > RAISE_AMOUNT:
            return ("FOLD", "CALL", "RAISE")
        if opp_pip - my_pip > 0:
            return ("FOLD", "CALL")

        # Need to bet while behind
        return ["CHECK", "RAISE"] if my_stack > RAISE_AMOUNT else ["CHECK"]

    def __str__(self):
        x = f"Street: {self.street}\n"
        x += f"History: {self.history}\n"
        x += f"Current Player: {self.current_player}\n"
        x += f"P1 Hole: {self.p1_hole}\n"
        x += f"P2 Hole: {self.p2_hole}\n"
        x += f"Board: {self.board}\n"
        x += f"Board Visable: {self.board_visable}\n"
        x += f"Dealer: {self.dealer}\n"
        x += f"Wealth: {self.stack}"
        return x

    def __repr__(self):
        return self.__str__()

    def to_tensor_cards(self, cards, length):
        """Encodes cards, fills (rank, suit)"""

        deck = []
        for card in cards:
            deck.append(self.encode_card(card))

        while len(deck) < length:
            deck.append((13, 4))

        return torch.tensor(deck, dtype=torch.long)

    def encode_card(self, card):
        """Encodes card (Rank, Suit)"""
        # (0, 13) for rank; (0, 3) for SUIT
        return (RANK_TO_INT[card[0]] - 2, SUIT_TO_INT[card[1]])

    def to_tensor_pot(self):
        """Encodes the amount in pot, normalized"""
        my_stack = self.stack[self.current_player]
        opp_stack = self.stack[3 - self.current_player]
        my_pip = self.pip[self.current_player]
        opp_pip = self.pip[3 - self.current_player]
        total_pot = self.pot

        return torch.tensor(
            [
                my_pip / 400.0,  # My contribution (normalized)
                opp_pip / 400.0,  # Opp contribution (normalized)
                total_pot / 800.0,  # Total pot (normalized)
                my_stack / 400.0,  # My remaining stack (normalized)
                (opp_pip - my_pip) / 400.0,  # Amount to call (normalized)
                (
                    RAISE_AMOUNT / total_pot if total_pot > 0 else 0.0
                ),  # Raise as pot fraction
            ],
            dtype=torch.float32,
        )

    def to_tensor_pos(self):
        """Encodes position information"""
        return torch.tensor(
            [
                1.0 if self.current_player == self.dealer else 0.0,  # Am I dealer?
                self.street / 4.0,  # Street normalized (0=preflop, 1=river)
            ],
            dtype=torch.float32,
        )

    def to_tensor_bet(self):
        """Encodes whether bets have occured"""
        return torch.ones(8)

    def to_tensor(self):
        return {
            "hole_cards": self.to_tensor_cards(
                self.p1_hole if self.current_player == 1 else self.p2_hole, 3
            ),
            "board_cards": self.to_tensor_cards(self.board_visable, 6),
            "pot_info": self.to_tensor_pot(),
            "position_info": self.to_tensor_pos(),
            "bet_occured" : self.to_tensor_bet(),
        }


if __name__ == "__main__":
    game = GameState(1)
    x = game.make_move("CALL")
    check = x.make_move("RAISE")
    m = check.make_move("CALL")

    y = m.make_move("REVEAL_0")
    z = y.make_move("REVEAL_1")

    print(z.get_valid_moves())
