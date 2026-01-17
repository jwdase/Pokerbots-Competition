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
    MOVES,
)
from ranking import compare_holdem_hands_int


class Moves(IntEnum):
    """Covers moves indexing"""

    NONE = 0

    # Active Moves
    CHECK = 1
    CALL = 2
    FOLD = 3
    RAISE = 4
    REVEAL_0 = 5
    REVEAL_1 = 6
    REVEAL_2 = 7


P1_ONEHOT = torch.tensor([1, 0], dtype=torch.long)
P2_ONEHOT = torch.tensor([0, 1], dtype=torch.long)
P1_D_WEALTH = torch.tensor([1, 2, 399, 398, 0], dtype=torch.long)
P2_D_WEALTH = torch.tensor([2, 1, 398, 399, 0], dtype=torch.long)


class TensorIndex(IntEnum):
    """Covers indexing for tensors"""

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

    # Contains the Street Numerical value
    STREET_START = 18

    # ONE-Hot for current Street
    STREET_PREFLOP = 19
    STREET_FLOP = 20
    STREET_POSTFLOP = 21
    STREET_TURN = 22
    STREET_RIVER = 23

    # Pot Percentage (0 --> 1)
    POT_SIZE_START = 24
    POT_SIZE_END = 29

    P1_PIP, P2_PIP, P1_STACK, P2_STACK, _ = tuple(
        i for i in range(POT_SIZE_START, POT_SIZE_END)
    )

    # History  (0 --> 8); size 16
    HISTORY_START = 29
    HISTORY_END = 45

    HISTORY_LEN_START = 45
    HISTORY_LEN_END = 46

    # Total Length
    LENGTH = 46


class Street(IntEnum):
    """Represents Progression State"""
    PREFLOP = 0
    FLOP = 1
    POSTFLOP = 2
    TURN = 3
    RIVER = 4


def gen_root(dealer, key):
    """Generate the root node"""
    # Vector of length LENGTH
    tensor = torch.zeros(TensorIndex.LENGTH, dtype=torch.long)

    # Put in front end key
    tensor[TensorIndex.KEY_START] = key

    # Put in cards values
    cards = torch.randperm(len(NUM_CARDS))[:10]
    tensor[TensorIndex.PLAYER_ONE_CARDS_START : TensorIndex.BOARD_CARDS_END] = cards

    # Denotes each contribution is empty right now
    tensor[TensorIndex.PLAYER_ONE_DISCARD_START] = EMPTY_CARD
    tensor[TensorIndex.PLAYER_TWO_DISCARD_START] = EMPTY_CARD

    # Dealer state, 1 : [1, 0]; 2 : [0, 1]
    tensor[TensorIndex.DEALER_START : TensorIndex.DEALER_END] = (
        P1_ONEHOT if dealer == 1 else P2_ONEHOT
    )

    # Player state, 1 : [1, 0]; 2 : [0, 1]
    tensor[TensorIndex.CURRENT_PLAYER_START : TensorIndex.CURRENT_PLAYER_END] = (
        P1_ONEHOT if dealer == 1 else P2_ONEHOT
    )

    # Set Street length to 0
    tensor[TensorIndex.STREET_START] = Street.PREFLOP

    # Set one-hot to street
    tensor[TensorIndex.STREET_PREFLOP] = 1

    # Tracks wealth contribution [1, 2, 399, 398] for dealer = 1
    tensor[TensorIndex.POT_SIZE_START : TensorIndex.POT_SIZE_END] = (
        P1_D_WEALTH if dealer == 1 else P2_D_WEALTH
    )

    return tensor

def get_key(state):
    """Returns the key of the state"""
    return int(state[TensorIndex.KEY_START].item())

def update_key(state, value):
    """Places new key"""
    state[TensorIndex.KEY_START] = value

def get_dealer(state):
    """Returns dealer: 1 or 2"""
    return 1 if state[TensorIndex.DEALER_START] > 0.5 else 2


def get_current_player(state):
    """Returns current player: 1 or 2"""
    return 1 if state[TensorIndex.CURRENT_PLAYER_START] > 0.5 else 2


def get_street(state):
    """Returns current street: 0-4"""
    return state[TensorIndex.STREET_START]


def get_pot(state):
    """Total of pot"""
    pip1 = state[TensorIndex.P1_PIP]
    pip2 = state[TensorIndex.P2_PIP]
    return pip1 + pip2


def get_pip(state, player):
    """Get pip for a player"""
    return state[TensorIndex.P1_PIP] if player == 1 else state[TensorIndex.P2_PIP]


def get_stack(state, player):
    """Get stack for a player"""
    return state[TensorIndex.P1_STACK] if player == 1 else state[TensorIndex.P2_STACK]


def get_history(state):
    n = int(state[TensorIndex.HISTORY_LEN_START].item())
    return state[TensorIndex.HISTORY_START : TensorIndex.HISTORY_START + n]


def get_history_str(state):
    """Extract history in terms of letters"""
    history = get_history(state).tolist()
    return tuple(IDX_TO_MOVES[hist] for hist in history)


def get_p1_hole(state):
    """Get player 1 hole cards"""
    cards = state[TensorIndex.PLAYER_ONE_CARDS_START : TensorIndex.PLAYER_ONE_CARDS_END]
    return cards[cards != EMPTY_CARD]


def get_p2_hole(state):
    """Get player 2 hole cards"""
    cards = state[TensorIndex.PLAYER_TWO_CARDS_START : TensorIndex.PLAYER_TWO_CARDS_END]
    return cards[cards != EMPTY_CARD]


def get_board(state):
    """Get unrevealed board cards"""
    return state[TensorIndex.BOARD_CARDS_START : TensorIndex.BOARD_CARDS_END]


def get_board_visible(state):
    """Get visible board cards based on number revealed"""
    num_revealed = int(state[TensorIndex.NUMBER_REVEALED_BOARD_CARDS_START].item())
    return state[
        TensorIndex.BOARD_CARDS_START : TensorIndex.BOARD_CARDS_START + num_revealed
    ]


def winner_showdown(state):
    """Returns winner: 1, 2, or 0 for tie."""
    # This would need to reconstruct the GameState temporarily
    # Or implement ranking logic for vectors
    # For now, placeholder

    # Get Each Players Hole Cards
    p1_hole = get_p1_hole(state).tolist()
    p2_hole = get_p2_hole(state).tolist()

    # Get Public Cards
    board = get_board_visible(state).tolist()
    board.append(state[TensorIndex.PLAYER_ONE_DISCARD_START].item())
    board.append(state[TensorIndex.PLAYER_TWO_DISCARD_START].item())

    return compare_holdem_hands_int(board, p1_hole, p2_hole)


def betting_round_complete(state):
    """Returns True if a betting round has completed, returns False if continuing"""
    history = get_history(state)

    if len(history) == 0:
        return False

    # Round ends by call
    last = history[-1]
    if last in (Moves.CALL, Moves.FOLD):
        return True

    # Double Check Completion
    if len(history) >= 2:
        a = history[-2]
        b = history[-1]

        if a == Moves.CHECK and b == Moves.CHECK:
            return True

    # Edge case where dealer CALLS at PREFLOP, allows opponent to bet
    street = get_street(state)
    dealer = get_dealer(state)

    if (
        street == Street.PREFLOP
        and len(history) == 2
        and history[0] == Moves.CALL
        and history[1] == Moves.CHECK
    ):
        return True

    return False


def is_terminal(state):
    """Checks whether a state is terminal, returns True, pot, winner"""
    history = get_history(state)
    current_player = get_current_player(state)
    street = get_street(state)

    # Returns values for folding logic
    if state[TensorIndex.HISTORY_LEN_START] >= 1 and history[-1] == Moves.FOLD:
        return True, get_pot(state), current_player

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

    if move == Moves.CALL:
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

    elif move == Moves.RAISE:
        if player == 1:
            state[TensorIndex.P1_STACK] -= RAISE_AMOUNT  # stack[1]
            state[TensorIndex.P1_PIP] += RAISE_AMOUNT  # pip[1]
        else:
            state[TensorIndex.P2_STACK] -= RAISE_AMOUNT  # stack[2]
            state[TensorIndex.P2_PIP] += RAISE_AMOUNT  # pip[2]


def update_card(state, move, player):
    """Removes cards from player holes and makes public"""
    reveal_idx = None

    # Figures out reveal index
    if move == Moves.REVEAL_0:
        reveal_idx = 0
    elif move == Moves.REVEAL_1:
        reveal_idx = 1
    elif move == Moves.REVEAL_2:
        reveal_idx = 2
    else:
        raise AssertionError(f"Move: {move} is not valid")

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
    street = int(get_street(state))

    # Edge case where history is blind
    if street == Street.PREFLOP:
        history = get_history(state)
        if len(history) == 2 and history[0] == Moves.CALL and history[1] == Moves.CHECK:
            return (Moves.REVEAL_0, Moves.REVEAL_1, Moves.REVEAL_2)

    # Reveals cards when at FLOP state
    if street == Street.FLOP:
        return (Moves.REVEAL_0, Moves.REVEAL_1, Moves.REVEAL_2)

    # Get pot contribution
    current_player = get_current_player(state)
    my_pip = get_pip(state, current_player)
    opp_pip = get_pip(state, 3 - current_player)
    my_stack = get_stack(state, current_player)

    # Can Fold, Call or Raise if we are behind in betting
    if opp_pip - my_pip > 0 and my_stack > RAISE_AMOUNT:
        return (Moves.FOLD, Moves.CALL, Moves.RAISE)
    if opp_pip - my_pip > 0:
        return (Moves.FOLD, Moves.CALL)

    # Can Check, or Raise if ahead
    return (Moves.CHECK, Moves.RAISE) if my_stack > RAISE_AMOUNT else (Moves.CHECK,)


def history_update(state, new_move):
    """
    Get current history and values for update
    """

    n = int(state[TensorIndex.HISTORY_LEN_START].item())
    cap = TensorIndex.HISTORY_END - TensorIndex.HISTORY_START

    # Option 1: Append to end of history
    if n < cap:
        state[TensorIndex.HISTORY_START + n] = int(new_move)
        state[TensorIndex.HISTORY_LEN_START] = 1 + n

    # Option 2: Right left and add new move, no lengthening of history
    else:
        state[TensorIndex.HISTORY_START : TensorIndex.HISTORY_END - 1] = state[
            TensorIndex.HISTORY_START + 1 : TensorIndex.HISTORY_END
        ].clone()
        state[TensorIndex.HISTORY_END - 1] = new_move


def make_move_interactive(state, enc):
    return make_move(state, MOVES_TO_IDX[enc])


def make_move(state, move):
    """
    Code to make a new move, returns a new state vector

    Args: State Vector; move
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
        P1_ONEHOT if new_player == 1 else P2_ONEHOT
    )

    # Update history
    history_update(new_state, move)

    if move in (Moves.CALL, Moves.RAISE):
        handle_raise_call(new_state, move, current_player)

    # Edge case where dealer CALLS at PREFLOP, allows opponent to bet
    new_history = get_history(new_state)

    if (
        street == Street.PREFLOP
        and len(new_history) == 1
        and move == Moves.CALL
        and dealer == current_player
    ):
        return new_state

    # Betting before FLOP
    if street == Street.PREFLOP:
        # If betting complete reveal next card in new state
        if betting_round_complete(new_state):
            # Update street
            new_state[TensorIndex.STREET_START] = Street.FLOP

            # Switch the One-Hot
            new_state[TensorIndex.STREET_PREFLOP] = 0
            new_state[TensorIndex.STREET_FLOP] = 1

            # Reveal two cards
            new_state[TensorIndex.NUMBER_REVEALED_BOARD_CARDS_START] = 2
            # Update current player to non-dealer
            new_player = 3 - dealer
            new_state[
                TensorIndex.CURRENT_PLAYER_START : TensorIndex.CURRENT_PLAYER_END
            ] = (P1_ONEHOT if new_player == 1 else P2_ONEHOT)

            return new_state

        # Reveal card of specific player
        return new_state

    # Revealing the FLOP
    if street == Street.FLOP:
        update_card(new_state, move, current_player)

        # If 4 cards revealed then step to Street.POSTFLOP
        if (
            new_state[TensorIndex.PLAYER_ONE_DISCARD_START] != EMPTY_CARD
            and new_state[TensorIndex.PLAYER_TWO_DISCARD_START] != EMPTY_CARD
        ):  # 4 cards revealed
            new_state[TensorIndex.STREET_START] = Street.POSTFLOP

            # Update One-Hot
            new_state[TensorIndex.STREET_FLOP] = 0
            new_state[TensorIndex.STREET_POSTFLOP] = 1

        return new_state

    # Betting rounds post flop
    if street in (Street.POSTFLOP, Street.TURN):
        # Reveals the next card when betting round is complete
        if betting_round_complete(new_state):
            # Move next board card to visible
            new_state[
                TensorIndex.NUMBER_REVEALED_BOARD_CARDS_START
            ] += 1  # Increment visible count

            # Update the One-Hot
            if new_state[TensorIndex.STREET_START] == Street.POSTFLOP:
                new_state[TensorIndex.STREET_POSTFLOP] = 0
                new_state[TensorIndex.STREET_TURN] = 1

            elif new_state[TensorIndex.STREET_START] == Street.TURN:
                new_state[TensorIndex.STREET_TURN] = 0
                new_state[TensorIndex.STREET_RIVER] = 1

            # Update State Lookup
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
    x += f"History: {tuple(get_history(state).tolist())}\n"
    x += f"Current Player: {get_current_player(state)}\n"
    x += f"P1 Hole: {tuple(get_p1_hole(state).tolist())}\n"
    x += f"P2 Hole: {tuple(get_p2_hole(state).tolist())}\n"
    x += f"Board: {tuple(get_board(state).tolist())}\n"
    x += f"Public Board: {tuple(get_board_visible(state).tolist())}\n"
    x += f"Player 1 Revealed: {state[TensorIndex.PLAYER_ONE_DISCARD_START].item()}\n"
    x += f"Player 2 Revealed: {state[TensorIndex.PLAYER_TWO_DISCARD_START].item()}\n"
    x += f"Dealer: {get_dealer(state)}\n"
    x += f"Pot: {get_pot(state)}\n"
    x += f"Stack P1: {get_stack(state, 1)}\n"
    x += f"Stack P2: {get_stack(state, 2)}\n"
    x += f"Key: {get_key(state)}\n"
    x += "-------------------"
    return x


if __name__ == "__main__":
    x1 = gen_root(1, 1)
    print("Initial state:")
    print(state_to_string(x1))

    print("\nValid moves:", get_valid_moves(x1))
    x2 = make_move_interactive(x1, "CALL")
    print(state_to_string(x2))

    print("\nValid moves:", get_valid_moves(x2))
    x3 = make_move_interactive(x2, "CHECK")
    print(state_to_string(x3))

    print("\nValid moves:", get_valid_moves(x3))
    x4 = make_move_interactive(x3, "REVEAL_0")
    print(state_to_string(x4))
