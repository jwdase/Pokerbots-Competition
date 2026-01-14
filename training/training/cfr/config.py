CARDS = tuple(num + suit for num in "23456789TJQKA" for suit in "HASD")

MOVES = ("CHECK", "CALL", "FOLD", "RAISE", "REVEAL_0", "REVEAL_1", "REVEAL_2")

ACT_TO_INDEX = {move : i for i, move in enumerate(MOVES)}

RANKS = "23456789TJQKA"
RANK_TO_INT = {r: i for i, r in enumerate(RANKS, start=2)}  # 2..14

SUITS = "HASD"
SUIT_TO_INT = {s : i for i, s in enumerate(SUITS)}
