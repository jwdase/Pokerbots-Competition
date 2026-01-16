CARDS = tuple(num + suit for num in "23456789TJQKA" for suit in "HASD")

NUM_CARDS = [i for i in range(0, 52)]
EMPTY_CARD = 52

MOVES = ("CHECK", "CALL", "FOLD", "RAISE", "REVEAL_0", "REVEAL_1", "REVEAL_2")

MOVES_TO_IDX = {"NONE" : 0, "CHECK": 1, "CALL": 2, "FOLD": 3, "RAISE": 4, "REVEAL_0": 5, "REVEAL_1": 6, "REVEAL_2": 7}
IDX_TO_MOVES = {id : move for move, id in MOVES_TO_IDX.items()}

ACT_TO_INDEX = {move : i for i, move in enumerate(MOVES)}

RANKS = "23456789TJQKA"
RANK_TO_INT = {r: i for i, r in enumerate(RANKS, start=2)}  # 2..14

SUITS = "HASD"
SUIT_TO_INT = {s : i for i, s in enumerate(SUITS)}

RAISE_AMOUNT = 100

