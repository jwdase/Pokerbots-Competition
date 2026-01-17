"""
Fast-ish pure-Python 5-card evaluator + best-of-N (N<=9) for cards encoded as ints 0..51.

Assumptions:
- Cards are ints 0..51.
- EMPTY_CARD can be 53 (or anything >= 52) and will be ignored.
- Encoding matches your CARDS ordering, BUT we do NOT need CARDS strings at all for ranking.
  We only assume: rank = card // 4, suit = card % 4, with ranks 2..14 mapped from 0..12.
  i.e. 0..3 are '2', 4..7 are '3', ..., 48..51 are 'A'.

If your CARDS ordering is different, adjust `rank_of(card)` and `suit_of(card)` accordingly.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, List, Optional, Sequence, Tuple

EMPTY_CARD = 53  # adjust if different


# ---------- card decoding (int -> rank/suit) ----------

# 0..12 => 2..14
_RANK_LUT = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]

def rank_of(card: int):
    # card in [0,51]
    return _RANK_LUT[card // 4]

def suit_of(card: int):
    # card in [0,51]
    return card & 3  # same as % 4, a bit faster


# ---------- 5-card ranking (returns comparable tuple) ----------

# Category order low->high:
# 0 high card
# 1 one pair
# 2 two pair
# 3 trips
# 4 straight
# 5 flush
# 6 full house
# 7 quads
# 8 straight flush

def _straight_high_from_ranks(ranks_desc: List[int]):
    """
    ranks_desc: 5 ranks sorted descending, may include duplicates? (we call only for unique-5).
    Returns high card of straight, with wheel as 5, else None.
    """
    # ranks_desc is length 5 and strictly unique
    hi = ranks_desc[0]
    lo = ranks_desc[4]
    if hi - lo == 4:
        return hi
    # wheel A-5: [14,5,4,3,2]
    if ranks_desc == [14, 5, 4, 3, 2]:
        return 5
    return None


def five_card_rank_int(cards5: Sequence[int]):
    """
    Rank exactly 5 cards given as ints 0..51. Higher tuple compares better.
    Returns (category, tiebreakers).
    """
    # Decode once
    r0 = rank_of(cards5[0]); s0 = suit_of(cards5[0])
    r1 = rank_of(cards5[1]); s1 = suit_of(cards5[1])
    r2 = rank_of(cards5[2]); s2 = suit_of(cards5[2])
    r3 = rank_of(cards5[3]); s3 = suit_of(cards5[3])
    r4 = rank_of(cards5[4]); s4 = suit_of(cards5[4])

    # Flush?
    is_flush = (s0 == s1 == s2 == s3 == s4)

    # Sort ranks descending (length 5) - use list + sort (fast enough for 5)
    ranks = [r0, r1, r2, r3, r4]
    ranks.sort(reverse=True)

    # Count ranks without Counter (faster for 5 elems)
    # Build (rank -> count) via small dict
    c: dict[int, int] = {}
    for r in ranks:
        c[r] = c.get(r, 0) + 1

    # Unique ranks desc
    uniq = sorted(c.keys(), reverse=True)

    # Straight check only if 5 unique
    straight_high = None
    if len(uniq) == 5:
        straight_high = _straight_high_from_ranks(uniq)

    is_straight = straight_high is not None

    # Straight flush
    if is_flush and is_straight:
        return (8, (straight_high,))

    # Compute counts pattern
    # Sort groups by (count desc, rank desc) so comparisons align with poker rules
    # Example: for full house, groups = [(3, trip_rank), (2, pair_rank)]
    groups = sorted(((cnt, r) for r, cnt in c.items()), reverse=True)
    counts_sorted = [g[0] for g in groups]  # e.g. [4,1], [3,2], [2,2,1], ...

    # Quads
    if counts_sorted == [4, 1]:
        quad_rank = groups[0][1]
        kicker = groups[1][1]
        return (7, (quad_rank, kicker))

    # Full house
    if counts_sorted == [3, 2]:
        trip_rank = groups[0][1]
        pair_rank = groups[1][1]
        return (6, (trip_rank, pair_rank))

    # Flush
    if is_flush:
        return (5, (ranks[0], ranks[1], ranks[2], ranks[3], ranks[4]))

    # Straight
    if is_straight:
        return (4, (straight_high,))

    # Trips
    if counts_sorted == [3, 1, 1]:
        trip_rank = groups[0][1]
        kickers = (groups[1][1], groups[2][1])  # already rank-desc due to sort key
        return (3, (trip_rank, *kickers))

    # Two pair
    if counts_sorted == [2, 2, 1]:
        pair_hi = groups[0][1]
        pair_lo = groups[1][1]
        kicker = groups[2][1]
        return (2, (pair_hi, pair_lo, kicker))

    # One pair
    if counts_sorted == [2, 1, 1, 1]:
        pair_rank = groups[0][1]
        kickers = (groups[1][1], groups[2][1], groups[3][1])
        return (1, (pair_rank, *kickers))

    # High card
    return (0, (ranks[0], ranks[1], ranks[2], ranks[3], ranks[4]))


# ---------- best-of-N ----------

def _filter_cards(cards: Iterable[int]):
    # Drop EMPTY_CARD and anything out of range
    out: List[int] = []
    for c in cards:
        if 0 <= c < 52:
            out.append(int(c))
    return out


def best_of_n_int(cards: Sequence[int]):
    """
    Best rank over all 5-card combos from N cards (N>=5).
    Cards are ints 0..51 (others ignored).
    """
    cards_f = _filter_cards(cards)
    n = len(cards_f)
    if n < 5:
        return None

    best: Optional[Tuple[int, Tuple[int, ...]]] = None
    # combinations creates tuples of ints; we pass directly
    for comb in combinations(cards_f, 5):
        r = five_card_rank_int(comb)
        if best is None or r > best:
            best = r
    return best


def compare_holdem_hands_int(
    board: Sequence[int],
    p1_hole: Sequence[int],
    p2_hole: Sequence[int],
):
    """
    Returns:
      0.0 if player 1 wins
      1.0 if player 2 wins
      0.5 if tie
    """
    p1_rank = best_of_n_int([*p1_hole, *board])
    p2_rank = best_of_n_int([*p2_hole, *board])

    if p1_rank is None or p2_rank is None:
        raise ValueError("Not enough valid cards to evaluate a 5-card hand.")

    if p1_rank > p2_rank:
        return 1
    if p2_rank > p1_rank:
        return 2
    return 0


# ---------- adaptor for your previous state-based function ----------

def best_holdem_hand_from_hole3_and_board_int(
    p1_hole3: Sequence[int],
    p2_hole3: Sequence[int],
    board_visible: Sequence[int],
):
    """
    If your game variant uses 3 hole cards and up to 6 visible board cards,
    just pass the ints here. Returns (p1_best_rank, p2_best_rank).
    """
    p1_rank = best_of_n_int([*p1_hole3, *board_visible])
    p2_rank = best_of_n_int([*p2_hole3, *board_visible])
    if p1_rank is None or p2_rank is None:
        raise ValueError("Not enough valid cards to evaluate hands.")
    return p1_rank, p2_rank
