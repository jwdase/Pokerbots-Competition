"""
Basic defined terms for our poker bot.
"""

from enum import IntEnum

# ================================
# Card encoding
#
# Each card is encoded as:
#     card_id = 4 * rank + suit
#
# Suit:
#     Hearts   = 0
#     Spades   = 1
#     Diamonds = 2
#     Clubs    = 3
#
# Rank:
#     2 -> 0
#     3 -> 1
#     4 -> 2
#     ...
# ================================

NUM_CARDS = list(range(52))
TOTAL_CARDS = len(NUM_CARDS)
EMPTY_CARD = 52

# ================================
# Moves
#
# NONE refers to no move
# ================================
class Moves(IntEnum):
    """Covers moves indexing"""
    NONE = 0
    
    CHECK = 1
    CALL = 2
    FOLD = 3
    RAISE = 4
    REVEAL_0 = 5
    REVEAL_1 = 6
    REVEAL_2 = 7

MOVES_TO_IDX = {move.name : move.value for move in Moves}
IDX_TO_MOVES = {move.value : move.name for move in Moves}
ALL_MOVES = list(Moves)
NUM_MOVES = len(ALL_MOVES)

# ================================
# TensorIndex
#
# Each Index refers to place where data is stored
# ================================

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

    # Pot Values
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

    PARENT_KEY = 46

    # Total Length
    LENGTH = 47

# ================================
# Represents progression through game state
#
# Preflop : Betting before cards revealed
# Flop : Reveal cards
# Postflop : Betting after cards revealed
# Turn : Betting with (5th card revealed)
# River : Betting with (6th card revealed)
# ================================

class Street(IntEnum):
    """Represents Progression State"""
    PREFLOP = 0
    FLOP = 1
    POSTFLOP = 2
    TURN = 3
    RIVER = 4

# ================================
# Current Raise Amount
# ================================

RAISE_AMOUNT = 200