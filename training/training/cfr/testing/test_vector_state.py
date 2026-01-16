"""Pytest suite for `vector_state.py`.

These tests focus on correctness of the *state machine* for the Pokerbots IAP 2026
"Toss or Hold'em" variant:

Key game specifics we test:
  - Blind posting and initial action order (dealer acts first preflop)
  - Flop reveals 2 board cards, then a discard ("toss") round where each player
    moves one of their 3 hole cards to the public board (stored as discards)
  - After both discards, postflop betting begins with the dealer's opponent
  - Turn and river reveal one additional board card each after a betting round ends

We intentionally keep tests independent of hand-ranking correctness by mocking
`compare_holdem_hands_int`.
"""

from __future__ import annotations

from vector_state import *

import importlib
import random

import pytest
import torch


@pytest.fixture(autouse=True)
def _determinism():
    """Make RNG deterministic across tests."""
    random.seed(0)
    torch.manual_seed(0)


@pytest.fixture
def vs():
    """Import fresh module instance."""
    import vector_state

    return importlib.reload(vector_state)


def _as_tuple(x: torch.Tensor):
    return tuple(int(v) for v in x.tolist())


def test_gen_root_structure_and_blinds(vs):
    state = vs.gen_root(dealer=1, key=123)
    assert isinstance(state, torch.Tensor)
    assert state.shape == (60,)
    assert state.dtype == torch.long

    # Key
    assert int(state[vs.TensorIndex.KEY_START]) == 123

    # Cards: 10 dealt, all within range and unique
    dealt = state[vs.TensorIndex.PLAYER_ONE_CARDS_START : vs.TensorIndex.BOARD_CARDS_END]
    dealt_list = [int(x) for x in dealt.tolist()]
    assert len(dealt_list) == 10
    assert len(set(dealt_list)) == 10
    assert all(0 <= c < len(vs.NUM_CARDS) for c in dealt_list)

    # Discards start empty
    assert int(state[vs.TensorIndex.PLAYER_ONE_DISCARD_START]) == int(vs.EMPTY_CARD)
    assert int(state[vs.TensorIndex.PLAYER_TWO_DISCARD_START]) == int(vs.EMPTY_CARD)

    # Street starts preflop, no board cards revealed
    assert int(vs.get_street(state)) == int(vs.Street.PREFLOP)
    assert int(state[vs.TensorIndex.NUMBER_REVEALED_BOARD_CARDS_START]) == 0
    assert _as_tuple(vs.get_board_visible(state)) == ()

    # Dealer and action order
    assert vs.get_dealer(state) == 1
    assert vs.get_current_player(state) == 1

    # Blinds (dealer SB=1, opponent BB=2) and stacks (400 - blind)
    assert int(state[vs.TensorIndex.P1_PIP]) == 1
    assert int(state[vs.TensorIndex.P2_PIP]) == 2
    assert int(state[vs.TensorIndex.P1_STACK]) == 399
    assert int(state[vs.TensorIndex.P2_STACK]) == 398
    assert vs.get_pot(state) == 3


def test_preflop_valid_moves_for_dealer(vs):
    state = vs.gen_root(dealer=1, key=1)
    moves = vs.get_valid_moves(state)
    # Behind by 1 due to blinds => fold/call/raise allowed.
    assert vs.Moves.FOLD in moves
    assert vs.Moves.CALL in moves
    assert vs.Moves.RAISE in moves


def test_make_move_does_not_mutate_original(vs):
    state = vs.gen_root(dealer=1, key=1)
    state2 = vs.make_move(state, vs.Moves.CALL)
    # Original must remain unchanged
    assert not torch.equal(state, state2)
    assert int(state[vs.TensorIndex.P1_PIP]) == 1
    assert int(state2[vs.TensorIndex.P1_PIP]) == 2


def test_preflop_call_then_opponent_check_advances_to_flop_and_sets_oop_to_discard(vs):
    state = vs.gen_root(dealer=1, key=1)

    # Dealer calls BB: pays 1
    s1 = vs.make_move(state, vs.Moves.CALL)
    assert vs.get_current_player(s1) == 2
    assert int(s1[vs.TensorIndex.P1_PIP]) == 2
    assert int(s1[vs.TensorIndex.P1_STACK]) == 398

    # Opponent checks: preflop betting ends -> flop dealt -> discard round begins (street FLOP)
    s2 = vs.make_move(s1, vs.Moves.CHECK)
    assert int(vs.get_street(s2)) == int(vs.Street.FLOP)
    assert int(s2[vs.TensorIndex.NUMBER_REVEALED_BOARD_CARDS_START]) == 2
    assert len(vs.get_board_visible(s2)) == 2

    # Out-of-position (non-dealer) should act first in discard round
    assert vs.get_dealer(s2) == 1
    assert vs.get_current_player(s2) == 2
    assert vs.get_valid_moves(s2) == (vs.Moves.REVEAL_0, vs.Moves.REVEAL_1, vs.Moves.REVEAL_2)


def test_discard_round_moves_card_from_hole_to_discard_and_empties_slot(vs):
    state = vs.gen_root(dealer=1, key=1)
    s_flop = vs.make_move(vs.make_move(state, vs.Moves.CALL), vs.Moves.CHECK)
    assert int(vs.get_street(s_flop)) == int(vs.Street.FLOP)

    # Current player is P2: reveal their 0th hole card
    p2_hole_before = vs.get_p2_hole(s_flop).clone()
    assert len(p2_hole_before) == 3
    revealed_card = int(p2_hole_before[0])
    s1 = vs.make_move(s_flop, vs.Moves.REVEAL_0)

    assert int(s1[vs.TensorIndex.PLAYER_TWO_DISCARD_START]) == revealed_card
    p2_hole_after = vs.get_p2_hole(s1)
    assert len(p2_hole_after) == 2
    assert revealed_card not in set(_as_tuple(p2_hole_after))

    # Dealer acts next in discard round
    assert vs.get_current_player(s1) == 1


def test_after_both_discards_street_advances_to_postflop(vs):
    state = vs.gen_root(dealer=1, key=1)
    s_flop = vs.make_move(vs.make_move(state, vs.Moves.CALL), vs.Moves.CHECK)

    s1 = vs.make_move(s_flop, vs.Moves.REVEAL_0)  # P2 discards
    assert int(vs.get_street(s1)) == int(vs.Street.FLOP)

    s2 = vs.make_move(s1, vs.Moves.REVEAL_1)  # P1 discards
    assert int(vs.get_street(s2)) == int(vs.Street.POSTFLOP)

    # Each player now has 2 hole cards
    assert len(vs.get_p1_hole(s2)) == 2
    assert len(vs.get_p2_hole(s2)) == 2


def test_postflop_action_order_starts_with_non_dealer(vs):
    state = vs.gen_root(dealer=1, key=1)
    s = vs.make_move(vs.make_move(state, vs.Moves.CALL), vs.Moves.CHECK)
    s = vs.make_move(s, vs.Moves.REVEAL_0)
    s = vs.make_move(s, vs.Moves.REVEAL_1)  # now POSTFLOP

    assert int(vs.get_street(s)) == int(vs.Street.POSTFLOP)
    # After P1 reveals second, current player flips to P2
    assert vs.get_current_player(s) == 2


def test_betting_round_complete_by_double_check(vs):
    state = vs.gen_root(dealer=1, key=1)

    # Reach POSTFLOP
    s = vs.make_move(vs.make_move(state, vs.Moves.CALL), vs.Moves.CHECK)
    s = vs.make_move(s, vs.Moves.REVEAL_0)
    s = vs.make_move(s, vs.Moves.REVEAL_1)
    assert int(vs.get_street(s)) == int(vs.Street.POSTFLOP)

    # Two checks should end the betting round and reveal the next board card (turn)
    s1 = vs.make_move(s, vs.Moves.CHECK)
    assert not vs.betting_round_complete(s1)
    s2 = vs.make_move(s1, vs.Moves.CHECK)
    assert int(vs.get_street(s2)) == int(vs.Street.TURN)
    assert int(s2[vs.TensorIndex.NUMBER_REVEALED_BOARD_CARDS_START]) == 3


def test_fold_is_terminal_and_awards_pot_to_other_player(vs):
    state = vs.gen_root(dealer=1, key=1)

    # Dealer folds immediately preflop
    s1 = vs.make_move(state, vs.Moves.FOLD)
    terminal, pot, winner = vs.is_terminal(s1)
    assert terminal is True
    assert pot == vs.get_pot(s1)

    # After a move, current_player is flipped; folding player should lose.
    assert winner == 2


def test_raise_updates_pip_and_stack_by_fixed_raise_amount(vs):
    state = vs.gen_root(dealer=1, key=1)
    assert vs.Moves.RAISE in vs.get_valid_moves(state)

    s1 = vs.make_move(state, vs.Moves.RAISE)
    # Dealer (P1) raises by fixed amount
    assert int(s1[vs.TensorIndex.P1_PIP]) == 1 + int(vs.RAISE_AMOUNT)
    assert int(s1[vs.TensorIndex.P1_STACK]) == 399 - int(vs.RAISE_AMOUNT)


def test_no_raise_when_stack_too_small(vs):
    state = vs.gen_root(dealer=1, key=1)
    # Force small stack so raise is illegal
    state[vs.TensorIndex.P1_STACK] = int(vs.RAISE_AMOUNT)
    moves = vs.get_valid_moves(state)
    assert vs.Moves.RAISE not in moves


def test_showdown_terminal_on_river_after_betting_round_complete(vs, monkeypatch):
    # Mock winner to avoid depending on ranking implementation.
    monkeypatch.setattr(vs, "compare_holdem_hands_int", lambda board, p1, p2: 1)

    # Build a state already at river with betting complete (last action CALL)
    state = vs.gen_root(dealer=1, key=1)
    state[vs.TensorIndex.STREET_START] = int(vs.Street.RIVER)
    state[vs.TensorIndex.HISTORY_START] = int(vs.Moves.CALL)

    terminal, pot, winner = vs.is_terminal(state)
    assert terminal is True
    assert pot == vs.get_pot(state)
    assert winner == 1
