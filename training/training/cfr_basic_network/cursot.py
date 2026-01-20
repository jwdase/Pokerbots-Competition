import torch
import torch.nn as nn
from config import NUM_MOVES, TensorIndex, EMPTY_CARD


class CardEmbedder(nn.Module):
    """Embeds cards from card_id (0-52) directly"""
    def __init__(self):
        super().__init__()
        # Rank: 0-12 + 1 for empty = 14 total
        # Suit: 0-3 + 1 for empty = 5 total  
        self.rank_embed = nn.Embedding(14, 8)
        self.suit_embed = nn.Embedding(5, 4)
        self.card_proj = nn.Linear(12, 16)

    def forward(self, card_ids):
        """
        Args:
            card_ids: [B, N] tensor of card IDs (0-51, 52=empty)
        Returns:
            [B, N, 16] embedded cards
        """
        # Decode card_id to rank/suit
        is_empty = card_ids >= EMPTY_CARD
        
        ranks = card_ids // 4
        suits = card_ids % 4
        
        # Empty cards get special index
        ranks = torch.where(is_empty, torch.tensor(13, device=card_ids.device), ranks)
        suits = torch.where(is_empty, torch.tensor(4, device=card_ids.device), suits)
        
        rank_emb = self.rank_embed(ranks)   # [B, N, 8]
        suit_emb = self.suit_embed(suits)   # [B, N, 4]
        
        return self.card_proj(torch.cat([rank_emb, suit_emb], dim=-1))  # [B, N, 16]


class ValueNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.card_embedder = CardEmbedder()

        # Input: hole (3 cards * 16) = 48, board (6 cards * 16) = 96
        self.input_hole = nn.Linear(48, 64)
        self.input_board = nn.Linear(96, 64)

        # Input: state features = 16 (bet:8, pot:6, pos:2)
        self.input_state = nn.Linear(16, 64)

        # Card branch
        self.fc1_branch1 = nn.Linear(128, 192)
        self.fc2_branch1 = nn.Linear(192, 192)
        self.fc3_branch1 = nn.Linear(192, 64)

        # State branch
        self.fc1_branch2 = nn.Linear(64, 64)

        # Merged
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 64)
        self.output = nn.Linear(64, NUM_MOVES)

        self.relu = nn.ReLU()

    def forward(self, states, perspective):
        """
        Args:
            states: [B, LENGTH] raw state tensors
            perspective: [B] tensor of 1s and 2s (which player's POV)
        Returns:
            [B, NUM_MOVES] logits
        """
        B = states.shape[0]
        device = states.device
        
        is_p1 = (perspective == 1).unsqueeze(-1)  # [B, 1]
        
        # === EXTRACT CARDS ===
        p1_cards = states[:, TensorIndex.PLAYER_ONE_CARDS_START:TensorIndex.PLAYER_ONE_CARDS_END]  # [B, 3]
        p2_cards = states[:, TensorIndex.PLAYER_TWO_CARDS_START:TensorIndex.PLAYER_TWO_CARDS_END]  # [B, 3]
        
        # Hole cards = your cards (opponent masked with EMPTY_CARD)
        hole_cards = torch.where(is_p1, p1_cards, p2_cards)  # [B, 3]
        
        # Board cards with visibility masking
        board_raw = states[:, TensorIndex.BOARD_CARDS_START:TensorIndex.BOARD_CARDS_END]  # [B, 4]
        num_revealed = states[:, TensorIndex.NUMBER_REVEALED_BOARD_CARDS_START:TensorIndex.NUMBER_REVEALED_BOARD_CARDS_END]  # [B, 1]
        
        # Mask unrevealed board cards
        board_idx = torch.arange(4, device=device).unsqueeze(0)  # [1, 4]
        board_mask = board_idx < num_revealed  # [B, 4]
        board_cards = torch.where(board_mask, board_raw, torch.full_like(board_raw, EMPTY_CARD))
        
        # Discards (always visible)
        p1_discard = states[:, TensorIndex.PLAYER_ONE_DISCARD_START:TensorIndex.PLAYER_ONE_DISCARD_END]  # [B, 1]
        p2_discard = states[:, TensorIndex.PLAYER_TWO_DISCARD_START:TensorIndex.PLAYER_TWO_DISCARD_END]  # [B, 1]
        
        # Full board = board (4) + discards (2) = 6 cards
        all_board = torch.cat([board_cards, p1_discard, p2_discard], dim=-1)  # [B, 6]
        
        # === EMBED CARDS ===
        hole_embed = self.card_embedder(hole_cards).flatten(1)   # [B, 48]
        board_embed = self.card_embedder(all_board).flatten(1)   # [B, 96]
        
        # === EXTRACT STATE FEATURES ===
        # Street one-hot [5]
        street = states[:, TensorIndex.STREET_PREFLOP:TensorIndex.STREET_RIVER + 1].float()  # [B, 5]
        
        # Dealer [2]
        dealer = states[:, TensorIndex.DEALER_START:TensorIndex.DEALER_END].float()  # [B, 2]
        
        # History length normalized [1]
        hist_len = states[:, TensorIndex.HISTORY_LEN_START:TensorIndex.HISTORY_LEN_END].float() / 16.0  # [B, 1]
        
        # bet_occured = street (5) + hist_len (1) + dealer (2) = 8
        bet_occured = torch.cat([street, hist_len, dealer], dim=-1)  # [B, 8]
        
        # Pot info [5] + total pot [1] = 6
        pot_raw = states[:, TensorIndex.POT_SIZE_START:TensorIndex.POT_SIZE_END].float()  # [B, 5]
        total_pot = (pot_raw[:, 0] + pot_raw[:, 1]).unsqueeze(-1)  # [B, 1]
        pot_info = torch.cat([pot_raw, total_pot], dim=-1) / 400.0  # [B, 6]
        
        # Position: am I acting? [2]
        current_player = states[:, TensorIndex.CURRENT_PLAYER_START:TensorIndex.CURRENT_PLAYER_END].float()  # [B, 2]
        # Flip for p2 perspective so network always sees from "my" view
        position_info = torch.where(is_p1.float(), current_player, 1.0 - current_player)  # [B, 2]
        
        # state_features = bet (8) + pot (6) + pos (2) = 16
        state_features = torch.cat([bet_occured, pot_info, position_info], dim=-1)  # [B, 16]
        
        # === FORWARD PASS ===
        # Card branch
        x_hole = self.input_hole(hole_embed)
        x_board = self.input_board(board_embed)
        
        x1 = self.relu(self.fc1_branch1(torch.cat([x_hole, x_board], dim=-1)))
        x2 = self.relu(self.fc2_branch1(x1))
        x3 = self.relu(self.fc3_branch1(x2))
        
        # State branch
        s1 = self.input_state(state_features)
        s2 = self.fc1_branch2(s1)
        
        # Merge
        m = self.relu(self.fc1(torch.cat([x3, s2], dim=-1)))
        m = self.relu(self.fc2(m))
        m = self.relu(self.fc3(m))
        
        return self.output(m)  # [B, NUM_MOVES]


def run_inference(self, nodes, frontier):
    """Batched forward pass."""
    if not frontier:
        return
    
    # Stack into batch tensors
    states = torch.stack([nodes[k].state for k in frontier])           # [B, LENGTH]
    perspectives = torch.tensor([nodes[k].traverser for k in frontier]) # [B]
    
    with torch.no_grad():
        logits = self.network(states, perspectives)  # [B, NUM_MOVES]
    
    # Assign policies with masking
    for i, node_key in enumerate(frontier):
        node = nodes[node_key]
        valid_moves = get_valid_moves(node.state)
        
        # Mask invalid actions
        mask = torch.full((NUM_MOVES,), float('-inf'))
        for m in valid_moves:
            mask[m] = 0
        
        probs = torch.softmax(logits[i] + mask, dim=-1)
        node.policy = [probs[m].item() for m in valid_moves]