"""
Rewriting state code into vector representation

NEED to FLIP PLAYER 1 CARDS and PLAYER 2 CARDS Depending on Player

CARDS are encoded 0 --> 52; 53 denotes no value
"""

## DEFINITIONS
# Key (1)
# Player 1 Cards (3)                0 --> 52    [Card0, Card1, Card2]
# Player 2 Cards (3)                0 --> 52    [Card0, Card1, Card2]
# Board Cards (4)                   0 --> 52    [Card1, Card2, Card0, Card1, Card2, Card3]
# Number Revealed Board Cards (1)   0 --> 3     [int]
# Dealer (2)                        0 --> 1     [0, 1]; [1, 0]
# Current Player (2)                0 --> 1     [0, 1]; [1, 0]
# Street (4)                        One-Hot     1, 2, 3, 4
# Pot Percentage (5)                0 --> 1     [float, float, float, float, float]
# History (16)                      0 --> 5     [Embedding]
# Pointers (8)                      int


## MOVES
# 0 : "CHECK"
# 1 : "CALL"
# 2 : "FOLD"
# 3 : "RAISE" : Amount = 100
# 4 : "REVEAL_0"
# 5 : "REVEAL_1"
# 6 : "REVEAL_2"

from enum import IntEnum
import torch
import random

from config import (
    NUM_CARDS,
    RANK_TO_INT,
    SUIT_TO_INT,
    MOVES_TO_IDX,
    IDX_TO_MOVES,
    RAISE_AMOUNT,
    EMPTY_CARD,
)
from ranking import best_holdem_hand_from_hole3_and_board


class TensorIndex(IntEnum):
    # Key index int (0 --> inf)
    KEY_START = 0
    KEY_END = 1

    # Player One Cards (0 --> 52)
    PLAYER_ONE_CARDS_START = 1
    PLAYER_ONE_CARDS_END = 4

    # Player Two Cards (0 --> 52)
    PLAYER_TWO_CARDS_START = 4
    PLAYER_TWO_CARDS_END = 7

    # Board Cards (0 --> 52)
    BOARD_CARDS_START = 7
    BOARD_CARDS_END = 11

    # Card From Player 1 (0 --> 52)
    PLAYER_ONE_DISCARD_START = 11
    PLAYER_ONE_DISCARD_END = 12

    # Discard From Player 2: (0 --> 52)
    PLAYER_TWO_DISCARD_START = 12
    PLAYER_TWO_DISCARD_END = 13

    # Number Revealed Board Cards: (0 --> 4)
    NUMBER_REVEALED_BOARD_CARDS_START = 13
    NUMBER_REVEALED_BOARD_CARDS_END = 14

    # Dealer: [1, 0]; [0, 1]
    DEALER_START = 14
    DEALER_END = 16

    # Current Player: [1, 0]; [0, 1]
    CURRENT_PLAYER_START = 16
    CURRENT_PLAYER_END = 18

    # Street: (0 --> 4)
    STREET_START = 18
    STREET_END = 19

    # Pot Percentage (0 --> 1)
    POT_SIZE_START = 19
    POT_SIZE_END = 24

    P1_PIP, P2_PIP, P1_STACK, P2_STACK, _ = tuple(i for i in range(19, 24))

    # History  (0 --> 8); size 16
    HISTORY_START = 24
    HISTORY_END = 40

    # Pointers
    POINTERS_START = 40
    POINTERS_END = 48


class Street:
    """Represents Progression State"""

    PREFLOP = 0
    FLOP = 1
    POSTFLOP = 2
    TURN = 3
    RIVER = 4


def gen_root(dealer, key):
    """Generate the root node"""
    # Vector of length 50
    tensor = torch.zeros(50)

    # Put in front end key
    tensor[TensorIndex.KEY_START] = key

    # Put in cards values
    cards = torch.tensor(random.sample(NUM_CARDS, 10))
    tensor[TensorIndex.PLAYER_ONE_CARDS_START : TensorIndex.BOARD_CARDS_END] = cards

    # Denotes each contribution is empty right now
    tensor[TensorIndex.PLAYER_ONE_DISCARD_START] = EMPTY_CARD
    tensor[TensorIndex.PLAYER_TWO_DISCARD_START] = EMPTY_CARD

    # Dealer state, player state
    tensor[TensorIndex.DEALER_START : TensorIndex.DEALER_END] = (
        torch.tensor([1, 0]) if dealer == 1 else torch.tensor([0, 1])
    )  # Dealer
    tensor[TensorIndex.CURRENT_PLAYER_START : TensorIndex.CURRENT_PLAYER_END] = (
        torch.tensor([1, 0]) if dealer == 1 else torch.tensor([0, 1])
    )  # Player

    # Distance through tensor
    tensor[TensorIndex.POT_SIZE_START : TensorIndex.POT_SIZE_END] = (
        torch.tensor([1, 2, 399, 398, 0])
        if dealer == 1
        else torch.tensor([2, 1, 398, 399, 0])
    )

    return tensor


def get_dealer(state):
    """Returns dealer: 1 or 2"""
    return 1 if state[TensorIndex.DEALER_START] > 0.5 else 2


def get_current_player(state):
    """Returns current player: 1 or 2"""
    return 1 if state[TensorIndex.CURRENT_PLAYER_START] > 0.5 else 2


def get_street(state):
    """Returns current street: 0-4"""
    return int(state[TensorIndex.STREET_START].item())


def get_pot(state):
    """Total of pot"""
    pip1 = state[TensorIndex.P1_PIP].item()
    pip2 = state[TensorIndex.P2_PIP].item()
    return pip1 + pip2


def get_pip(state, player):
    """Get pip for a player"""
    if player == 1:
        return state[TensorIndex.P1_PIP].item()
    else:
        return state[TensorIndex.P2_PIP].item()


def get_stack(state, player):
    """Get stack for a player"""
    if player == 1:
        return state[TensorIndex.P1_STACK].item()
    else:
        return state[TensorIndex.P2_STACK].item()


def get_history(state):
    """Extract history from state vector (stored in positions 25-40)"""
    history = []

    for move in state[TensorIndex.HISTORY_START : TensorIndex.HISTORY_END]:
        move_idx = int(move.item())

        # Neglect the moves with 0
        move = IDX_TO_MOVES[move_idx]
        if move == "NONE":
            break

        history.append(move)

    return tuple(history)


def get_p1_hole(state):
    """Get player 1 hole cards"""
    cards = state[TensorIndex.PLAYER_ONE_CARDS_START:TensorIndex.PLAYER_ONE_CARDS_END]
    return cards[cards != EMPTY_CARD].tolist()

def get_p2_hole(state):
    """Get player 2 hole cards"""
    cards = state[TensorIndex.PLAYER_TWO_CARDS_START:TensorIndex.PLAYER_TWO_CARDS_END]
    return cards[cards != EMPTY_CARD].tolist()
    
def get_board(state):
    """Get unrevealed board cards"""
    return state[TensorIndex.BOARD_CARDS_START:TensorIndex.BOARD_CARDS_END].tolist()

def get_board_visible(state):
    """Get visible board cards based on number revealed"""
    num_revealed = int(state[TensorIndex.NUMBER_REVEALED_BOARD_CARDS_START].item())
    return state[TensorIndex.BOARD_CARDS_START: TensorIndex.BOARD_CARDS_START + num_revealed].tolist()

def winner_showdown(state):
    """Returns winner: 1, 2, or 0 for tie."""
    # This would need to reconstruct the GameState temporarily 
    # Or implement ranking logic for vectors
    # For now, placeholder
    p1_hole = get_p1_hole(state)
    p2_hole = get_p2_hole(state)
    board_visible = get_board_visible(state)

    # Would need to call ranking function with proper card representation
    # Placeholder return
    return 0


def betting_round_complete(state):
    """Returns True if a betting round has completed, returns False if continuing"""
    history = get_history(state)

    if not history:
        return False

    # Round ends by call
    last = history[-1]
    if last in {"CALL", "FOLD"}:
        return True

    # Double Check Completion
    if len(history) >= 2:
        a = history[-2]
        b = history[-1]

        if a == "CHECK" and b == "CHECK":
            return True

    # Edge case where dealer CALLS at PREFLOP, allows opponent to bet
    street = get_street(state)
    dealer = get_dealer(state)
    current_player = get_current_player(state)

    if street == Street.PREFLOP and history == ("CALL", "CHECK"):
        return True

    return False


def is_terminal(state):
    """Checks whether a state is terminal, returns True, pot, winner"""
    history = get_history(state)
    current_player = get_current_player(state)
    street = get_street(state)

    # Returns values for folding logic
    if history and history[-1] == "FOLD":
        winner = 2 if current_player == 1 else 1
        return True, get_pot(state), winner

    # Returns values for showdown logic
    if street == Street.RIVER and betting_round_complete(state):
        winner = winner_showdown(state)
        if winner == 1:
            return True, get_pot(state), 1
        if winner == 2:
            return True, get_pot(state), 2
        return True, get_pot(state), 0

    # Return nothing if not terminal
    return (False, None, None)


def handle_raise_call(state, move, player):
    """Correctly updates players account when betting"""
    opp = 3 - player

    if move == "CALL":
        pip_opp = get_pip(state, opp)
        pip_player = get_pip(state, player)
        amount = pip_opp - pip_player

        # Update stack and pip
        if player == 1:
            state[TensorIndex.P1_STACK] -= amount  # stack[1]
            state[TensorIndex.P1_PIP] += amount  # pip[1]
        else:
            state[TensorIndex.P2_STACK] -= amount  # stack[2]
            state[TensorIndex.P2_PIP] += amount  # pip[2]

    elif move == "RAISE":
        if player == 1:
            state[TensorIndex.P1_STACK] -= RAISE_AMOUNT  # stack[1]
            state[TensorIndex.P1_PIP] += RAISE_AMOUNT  # pip[1]
        else:
            state[TensorIndex.P2_STACK] -= RAISE_AMOUNT  # stack[2]
            state[TensorIndex.P2_PIP] += RAISE_AMOUNT  # pip[2]


def update_card(state, move, player):
    """Removes cards from player holes and makes public"""
    reveal_idx = int(move.split("_")[1])

    if player == 1:
        state[TensorIndex.PLAYER_ONE_DISCARD_START] = state[
            TensorIndex.PLAYER_ONE_CARDS_START + reveal_idx
        ]
        state[TensorIndex.PLAYER_ONE_CARDS_START + reveal_idx] = EMPTY_CARD
    else:
        state[TensorIndex.PLAYER_TWO_DISCARD_START] = state[
            TensorIndex.PLAYER_TWO_CARDS_START + reveal_idx
        ]
        state[TensorIndex.PLAYER_TWO_CARDS_START + reveal_idx] = EMPTY_CARD


def get_valid_moves(state):
    """Returns a list of valid moves for our state"""
    street = get_street(state)

    # Reveals cards when at FLOP state
    if street == Street.FLOP:
        return ("REVEAL_0", "REVEAL_1", "REVEAL_2")

    # Get pot contribution
    current_player = get_current_player(state)
    my_pip = get_pip(state, current_player)
    opp_pip = get_pip(state, 3 - current_player)
    my_stack = get_stack(state, current_player)

    # Can Fold, Call or Raise if we are behind in betting
    if opp_pip - my_pip > 0 and my_stack > RAISE_AMOUNT:
        return ("FOLD", "CALL", "RAISE")
    if opp_pip - my_pip > 0:
        return ("FOLD", "CALL")

    # Need to bet while behind
    return ("CHECK", "RAISE") if my_stack > RAISE_AMOUNT else ("CHECK",)


def history_update(state, new_move):
    """
    Get current history and values for update
    """

    # Option 1: Right shift and add new move
    if state[TensorIndex.HISTORY_END - 1].item() != 0:
        return torch.hstack(
            state[TensorIndex.HISTORY_START + 1 : TensorIndex.HISTORY_END]
            + torch.tensor(MOVES_TO_IDX[new_move])
        )

    # Option 2: Add at first non-zero
    history = torch.zeros(TensorIndex.HISTORY_END - TensorIndex.HISTORY_START)

    for i in range(len(history)):
        if state[TensorIndex.HISTORY_START + i] == 0:
            history[i] = MOVES_TO_IDX[new_move]
            return history

        history[i] = state[TensorIndex.HISTORY_START + i]

    return history


def make_move(state, move):
    """
    Code to make a new move, returns a new state vector

    Args: [CALL, RAISE, CHECK, FOLD, REVEAL_0, REVEAL_1, REVEAL_2]
    Returns: New state vector

    Creates a new_state with move applied and updates internal
    variables so it correctly describes the new state
    """
    valid_moves = get_valid_moves(state)
    assert move in valid_moves, f"Move: {move} is not Valid. Valid moves: {valid_moves}"

    # Copy state
    new_state = state.clone()

    # Get current info
    current_player = get_current_player(state)
    street = get_street(state)
    dealer = get_dealer(state)

    # Update current player
    new_player = 3 - current_player
    new_state[TensorIndex.CURRENT_PLAYER_START : TensorIndex.CURRENT_PLAYER_END] = (
        torch.tensor([1, 0]) if new_player == 1 else torch.tensor([0, 1])
    )

    # Update history
    new_state[TensorIndex.HISTORY_START : TensorIndex.HISTORY_END] = history_update(
        state, move
    )

    if move in ("CALL", "RAISE"):
        handle_raise_call(new_state, move, current_player)

    # Edge case where dealer CALLS at PREFLOP, allows opponent to bet
    new_history = get_history(new_state)
    if (
        street == Street.PREFLOP
        and len(new_history) == 1
        and move == "CALL"
        and dealer == current_player
    ):
        return new_state

    # Betting before FLOP
    if street == Street.PREFLOP:
        # If betting complete reveal next card in new state
        if betting_round_complete(new_state):
            # Move first 2 board cards to visible
            # Update street
            new_state[TensorIndex.STREET_START] = Street.FLOP
            # Update current player to non-dealer
            new_player = 3 - dealer
            new_state[
                TensorIndex.CURRENT_PLAYER_START : TensorIndex.CURRENT_PLAYER_END
            ] = (torch.tensor([1, 0]) if new_player == 1 else torch.tensor([0, 1]))

        return new_state

    # Revealing the FLOP
    if street == Street.FLOP:
        update_card(new_state, move, current_player)

        if (
            new_state[TensorIndex.NUMBER_REVEALED_BOARD_CARDS_START] >= 2
        ):  # 4 cards revealed
            new_state[TensorIndex.STREET_START] = Street.POSTFLOP

        return new_state

    # Betting rounds post flop
    if street in [Street.POSTFLOP, Street.TURN]:
        # Reveals the next card when betting round is complete
        if betting_round_complete(new_state):
            # Move next board card to visible
            new_state[
                TensorIndex.NUMBER_REVEALED_BOARD_CARDS_START
            ] += 1  # Increment visible count
            new_state[TensorIndex.STREET_START] += 1  # Increment street

        # Continues betting round until complete
        return new_state

    # Betting round continues until terminal call
    if street == Street.RIVER:
        return new_state

    raise AssertionError("Invalid state reached")


def state_to_string(state):
    """Convert state vector to readable string"""
    x = f"Street: {get_street(state)}\n"
    x += f"History: {get_history(state)}\n"
    x += f"Current Player: {get_current_player(state)}\n"
    x += f"P1 Hole: {get_p1_hole(state)}\n"
    x += f"P2 Hole: {get_p2_hole(state)}\n"
    x += f"Board: {get_board(state)}\n"
    x += f"Dealer: {get_dealer(state)}\n"
    x += f"Pot: {get_pot(state)}\n"
    x += f"Stack P1: {get_stack(state, 1)}\n"
    x += f"Stack P2: {get_stack(state, 2)}"
    return x


if __name__ == "__main__":
    x1 = gen_root(1, 1)
    print("Initial state:")
    print(state_to_string(x1))

    print("\nValid moves:", get_valid_moves(x1))
    x2 = make_move(x1, "CALL")
    print(state_to_string(x2))
    
    print("\nValid moves:", get_valid_moves(x2))
    x3 = make_move(x2, "CHECK")
    print(state_to_string(x3))

    print("\nValid moves:", get_valid_moves(x3))
    x4 = make_move(x3, "REVEAL_0")
    print(state_to_string(x4))


