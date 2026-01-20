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

        # Empty cards get special embedding index
        ranks = torch.where(is_empty, torch.tensor(13, device=card_ids.device), ranks)
        suits = torch.where(is_empty, torch.tensor(4, device=card_ids.device), suits)

        rank_emb = self.rank_embed(ranks)   # [B, N, 8]
        suit_emb = self.suit_embed(suits)   # [B, N, 4]

        return self.card_proj(torch.cat([rank_emb, suit_emb], dim=-1))  # [B, N, 16]


class HistoryAttention(nn.Module):
    """Self-attention over action history with positional encoding"""
    def __init__(self, num_actions=8, embed_dim=32, num_heads=4, out_dim=64, max_len=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_len = max_len
        
        self.action_embed = nn.Embedding(num_actions, embed_dim)
        self.pos_embed = nn.Embedding(max_len, embed_dim)
        
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, out_dim)
        
        # For empty history, use a learnable default
        self.empty_default = nn.Parameter(torch.randn(out_dim))

    def forward(self, history, history_len):
        """
        Args:
            history: [B, max_len] action indices (0-7)
            history_len: [B] actual lengths (0 to max_len)
        Returns:
            [B, out_dim] history encoding
        """
        B = history.shape[0]
        device = history.device
        
        # Handle empty history case
        empty_mask = history_len == 0
        
        # Embed actions + positional encoding
        pos_ids = torch.arange(self.max_len, device=device).unsqueeze(0).expand(B, -1)
        embedded = self.action_embed(history) + self.pos_embed(pos_ids)  # [B, max_len, embed_dim]
        
        # Create attention mask: True = ignore this position
        seq_mask = torch.arange(self.max_len, device=device).unsqueeze(0) >= history_len.unsqueeze(1)  # [B, max_len]
        
        # Self-attention (handle fully masked sequences)
        # For empty sequences, we'll use the default; for others, compute attention
        attn_out, _ = self.attention(
            embedded, embedded, embedded,
            key_padding_mask=seq_mask,
            need_weights=False
        )
        attn_out = self.norm(attn_out + embedded)  # Residual + norm: [B, max_len, embed_dim]
        
        # Masked mean pooling over valid positions
        valid_mask = (~seq_mask).unsqueeze(-1).float()  # [B, max_len, 1]
        summed = (attn_out * valid_mask).sum(dim=1)     # [B, embed_dim]
        counts = valid_mask.sum(dim=1).clamp(min=1)     # [B, 1]
        pooled = summed / counts                         # [B, embed_dim]
        
        output = self.proj(pooled)  # [B, out_dim]
        
        # Replace empty history outputs with learned default
        output = torch.where(
            empty_mask.unsqueeze(-1),
            self.empty_default.unsqueeze(0).expand(B, -1),
            output
        )
        
        return output


class ValueNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        # Card embedding
        self.card_embedder = CardEmbedder()

        # History encoding with attention
        self.history_encoder = HistoryAttention(
            num_actions=8, embed_dim=32, num_heads=4, out_dim=64, max_len=16
        )

        # Card branch inputs: Hole (3 cards * 16) = 48; Board (6 cards * 16) = 96
        self.input_hole = nn.Linear(48, 64)
        self.input_board = nn.Linear(96, 64)

        # State branch input: street(5) + dealer(2) + pot(6) + pos(2) = 15
        self.input_state = nn.Linear(15, 64)

        # Card branch layers
        self.fc1_branch1 = nn.Linear(128, 192)
        self.fc2_branch1 = nn.Linear(192, 192)
        self.fc3_branch1 = nn.Linear(192, 64)

        # State branch layer
        self.fc1_branch2 = nn.Linear(64, 64)

        # Merged branch: cards(64) + state(64) + history(64) = 192
        self.fc1 = nn.Linear(192, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 64)
        self.output = nn.Linear(64, NUM_MOVES)

        self.relu = nn.ReLU()

    def forward(self, states):
        """
        Batched forward pass with perspective-aware card masking.
        
        Args:
            states: [B, LENGTH] raw state tensors
            perspective: [B] tensor of 1s and 2s (which player's POV)
        Returns:
            [B, NUM_MOVES] logits
        """
        B = states.shape[0]
        device = states.device

        is_p1 = (states[:, TensorIndex.CURRENT_PLAYER_START] == 1).unsqueeze(-1)  # [B, 1]


        # === EXTRACT AND MASK CARDS ===
        p1_cards = states[:, TensorIndex.PLAYER_ONE_CARDS_START:TensorIndex.PLAYER_ONE_CARDS_END]
        p2_cards = states[:, TensorIndex.PLAYER_TWO_CARDS_START:TensorIndex.PLAYER_TWO_CARDS_END]

        # Hole cards = perspective player's cards
        hole_cards = torch.where(is_p1, p1_cards, p2_cards)  # [B, 3]

        # Board cards with visibility masking
        board_raw = states[:, TensorIndex.BOARD_CARDS_START:TensorIndex.BOARD_CARDS_END]  # [B, 4]
        num_revealed = states[:, TensorIndex.NUMBER_REVEALED_BOARD_CARDS_START].unsqueeze(-1)  # [B, 1]

        board_idx = torch.arange(4, device=device).unsqueeze(0)  # [1, 4]
        board_mask = board_idx < num_revealed  # [B, 4]
        board_cards = torch.where(board_mask, board_raw, torch.full_like(board_raw, EMPTY_CARD))

        # Discards (always visible)
        p1_discard = states[:, TensorIndex.PLAYER_ONE_DISCARD_START:TensorIndex.PLAYER_ONE_DISCARD_END]
        p2_discard = states[:, TensorIndex.PLAYER_TWO_DISCARD_START:TensorIndex.PLAYER_TWO_DISCARD_END]

        # Full board = board (4) + discards (2) = 6 cards
        all_board = torch.cat([board_cards, p1_discard, p2_discard], dim=-1)  # [B, 6]

        # === EMBED CARDS ===
        hole_embed = self.card_embedder(hole_cards).flatten(1)   # [B, 48]
        board_embed = self.card_embedder(all_board).flatten(1)   # [B, 96]

        # === ENCODE HISTORY ===
        history = states[:, TensorIndex.HISTORY_START:TensorIndex.HISTORY_END].long()  # [B, 16]
        history_len = states[:, TensorIndex.HISTORY_LEN_START].long()  # [B]
        history_embed = self.history_encoder(history, history_len)  # [B, 64]

        # === EXTRACT STATE FEATURES ===
        # Street one-hot [5]
        street = states[:, TensorIndex.STREET_PREFLOP:TensorIndex.STREET_RIVER + 1].float()

        # Dealer [2]
        dealer = states[:, TensorIndex.DEALER_START:TensorIndex.DEALER_END].float()

        # Pot info [5] + total pot [1] = 6, normalized
        pot_raw = states[:, TensorIndex.POT_SIZE_START:TensorIndex.POT_SIZE_END].float()
        total_pot = (pot_raw[:, 0] + pot_raw[:, 1]).unsqueeze(-1)
        pot_info = torch.cat([pot_raw, total_pot], dim=-1) / 400.0  # [B, 6]

        # Position: current player from perspective view [2]
        current_player = states[:, TensorIndex.CURRENT_PLAYER_START:TensorIndex.CURRENT_PLAYER_END].float()
        position_info = torch.where(is_p1, current_player, 1.0 - current_player)  # [B, 2]

        # state_features = street(5) + dealer(2) + pot(6) + pos(2) = 15
        state_features = torch.cat([street, dealer, pot_info, position_info], dim=-1)  # [B, 15]

        # === CARD BRANCH ===
        x_hole = self.input_hole(hole_embed)    # [B, 64]
        x_board = self.input_board(board_embed)  # [B, 64]

        x1 = self.relu(self.fc1_branch1(torch.cat([x_hole, x_board], dim=-1)))  # [B, 192]
        x2 = self.relu(self.fc2_branch1(x1))  # [B, 192]
        x_cards = self.relu(self.fc3_branch1(x2))  # [B, 64]

        # === STATE BRANCH ===
        x_state = self.input_state(state_features)  # [B, 64]
        x_state = self.fc1_branch2(x_state)  # [B, 64]

        # === MERGE ALL THREE: cards + state + history ===
        merged = torch.cat([x_cards, x_state, history_embed], dim=-1)  # [B, 192]

        x = self.relu(self.fc1(merged))  # [B, 128]
        x = self.relu(self.fc2(x))       # [B, 64]
        x = self.relu(self.fc3(x))       # [B, 64]

        return self.output(x)  # [B, NUM_MOVES]


if __name__ == "__main__":
    # Quick test
    network = ValueNetwork()
    
    # Create dummy batch
    B = 4
    dummy_states = torch.zeros(B, TensorIndex.LENGTH, dtype=torch.long)
    dummy_perspective = torch.tensor([1, 2, 1, 2])
    
    output = network(dummy_states, dummy_perspective)
    print(f"Output shape: {output.shape}")  # Should be [4, NUM_MOVES]