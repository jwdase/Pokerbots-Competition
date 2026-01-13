from itertools import combinations
from collections import Counter
from typing import List, Tuple, Optional

from config import RANKS, RANK_TO_INT

def parse_card(card):
    """'Jh' -> (11, 'h')"""
    card = card.strip()
    return RANK_TO_INT[card[0].upper()], card[1].lower()

def five_card_rank(cards5):
    """
    Returns a comparable hand rank for exactly 5 cards.
    Higher is better.
    Output: (category, tiebreakers...)
    category order (low->high):
      0 high card
      1 one pair
      2 two pair
      3 trips
      4 straight
      5 flush
      6 full house
      7 quads
      8 straight flush
    """
    ranks = sorted((parse_card(c)[0] for c in cards5), reverse=True)
    suits = [parse_card(c)[1] for c in cards5]
    is_flush = len(set(suits)) == 1

    counts = Counter(ranks)
    # sort by (count desc, rank desc)
    groups = sorted(((cnt, r) for r, cnt in counts.items()), reverse=True)
    counts_sorted = sorted(counts.values(), reverse=True)

    # Straight handling (including wheel A-5)
    unique = sorted(set(ranks), reverse=True)
    straight_high = None
    if len(unique) == 5:
        # normal straight
        if unique[0] - unique[4] == 4:
            straight_high = unique[0]
        # wheel: A,5,4,3,2 => treat as 5-high straight
        elif unique == [14, 5, 4, 3, 2]:
            straight_high = 5

    is_straight = straight_high is not None

    # Straight flush
    if is_straight and is_flush:
        return (8, (straight_high,))

    # Quads
    if counts_sorted == [4, 1]:
        quad_rank = max(r for r, c in counts.items() if c == 4)
        kicker = max(r for r, c in counts.items() if c == 1)
        return (7, (quad_rank, kicker))

    # Full house
    if counts_sorted == [3, 2]:
        trip_rank = max(r for r, c in counts.items() if c == 3)
        pair_rank = max(r for r, c in counts.items() if c == 2)
        return (6, (trip_rank, pair_rank))

    # Flush
    if is_flush:
        return (5, tuple(sorted(ranks, reverse=True)))

    # Straight
    if is_straight:
        return (4, (straight_high,))

    # Trips
    if counts_sorted == [3, 1, 1]:
        trip_rank = max(r for r, c in counts.items() if c == 3)
        kickers = sorted((r for r, c in counts.items() if c == 1), reverse=True)
        return (3, (trip_rank, *kickers))

    # Two pair
    if counts_sorted == [2, 2, 1]:
        pair_ranks = sorted((r for r, c in counts.items() if c == 2), reverse=True)
        kicker = max(r for r, c in counts.items() if c == 1)
        return (2, (pair_ranks[0], pair_ranks[1], kicker))

    # One pair
    if counts_sorted == [2, 1, 1, 1]:
        pair_rank = max(r for r, c in counts.items() if c == 2)
        kickers = sorted((r for r, c in counts.items() if c == 1), reverse=True)
        return (1, (pair_rank, *kickers))

    # High card
    return (0, tuple(sorted(ranks, reverse=True)))


def best_of_seven(cards7):
    """Best rank over all 5-card combinations from 7 cards."""
    best = None
    for comb in combinations(cards7, 5):
        r = five_card_rank(list(comb))
        if best is None or r > best:
            best = r
    assert best is not None
    return best


def best_of_n(cards):
    """Best rank over all 5-card combinations from N cards (N >= 5)."""
    if len(cards) < 5:
        return None
    best = None
    for comb in combinations(cards, 5):
        r = five_card_rank(list(comb))
        if best is None or r > best:
            best = r
    return best


def best_holdem_hand_from_hole3_and_board(state):
    """
    Evaluate best hand from 2 hole cards + 6 board cards (8 total).
    Returns the best 5-card poker hand from those 8 cards for each player.
    """
    p1_hole = list(state.p1_hole)
    p2_hole = list(state.p2_hole)
    
    # Use board_visable which contains the revealed community cards (6 at showdown)
    board = list(state.board_visable)
    
    # Each player has 2 hole cards + 6 board cards = 8 cards total
    # Find best 5-card hand from these 8 cards
    p1_cards = p1_hole + board
    p2_cards = p2_hole + board
    
    best_rank_p1 = best_of_n(p1_cards)
    best_rank_p2 = best_of_n(p2_cards)
    
    assert best_rank_p1 is not None and best_rank_p2 is not None, \
        f"Could not evaluate hands. P1: {len(p1_cards)} cards, P2: {len(p2_cards)} cards"
    
    return best_rank_p1, best_rank_p2