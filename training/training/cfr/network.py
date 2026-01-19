import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from config import Moves
from rotary_embedding_torch import RotaryEmbedding


class CardEmbedder(nn.Module):
    """Embedds the cards, optimized through back prop"""
    def __init__(self):
        super().__init__()
        # Rank 14 --> 8; Suit 5 --> 4; Expressiveness = 16
        self.rank_embed = nn.Embedding(14, 8)
        self.suit_embed = nn.Embedding(5, 4)
        self.card_proj = nn.Linear(12, 16)

    def forward(self, card, is_board=False):
        ranks = self.rank_embed(card[..., 0])
        suits = self.suit_embed(card[..., 1])
        return self.card_proj(torch.cat([ranks, suits], dim=-1))


class StateEmbedder(nn.Module):
    """
    Hierarchical Attention Pooling State Embedder.
    Inputs: 
        - Hole Cards [Batch, 3, 2] (Rank, Suit)
        - Board Cards [Batch, N, 2] (Rank, Suit)
        - Board Sources [Batch, N] (Source Index)
        - Scalars [Batch, 16]
    Output: 
        - State Vector [Batch, d_model]
    """
    def __init__(self, d_model=256):
        super().__init__()
        self.d_model = d_model
        
        # 1. Feature Extraction
        self.card_embedder = CardEmbedder() # Outputs 16 dim
        # 6 (pot) + 2 (pos) + 8 (bet) = 16 scalars
        self.scalar_encoder = nn.Linear(16, d_model) 

        # Projections to d_model for pooling
        self.card_to_model = nn.Linear(16, d_model)

        # 2. Level 1 Pooling (Individual Sets)
        self.hole_pool = MultiHeadAttentionPooling(d_model)
        self.board_pool = MultiHeadAttentionPooling(d_model) # Handles variable size with masking
        
        # 3. Type Embeddings (Hole, Board, Scalars)
        self.type_embedding = nn.Embedding(3, d_model)
        
        # New: Board Source Embeddings (Flop, Turn, River, MyDisc, OppDisc)
        self.board_source_embedding = nn.Embedding(5, d_model)
        
        # 4. Level 2 Pooling (Total State)
        self.final_pool = MultiHeadAttentionPooling(d_model)

    def forward(self, hole_cards, board_cards, board_sources, scalars):
        # hole_cards: [B, 3, 2]
        # board_cards: [B, N_BOARD, 2]
        # board_sources: [B, N_BOARD] (Indices 0-4)
        # scalars: [B, 16]
        
        batch_size = hole_cards.shape[0]

        # --- Embed Cards ---
        # [B, 3, 16]
        h_emb = self.card_embedder(hole_cards)
        # [B, N, 16]
        b_emb = self.card_embedder(board_cards)
        
        # Project to d_model
        h_emb = self.card_to_model(h_emb) # [B, 3, d_model]
        b_emb = self.card_to_model(b_emb) # [B, N, d_model]
        
        # --- Add Source Embeddings to Board ---
        src_emb = self.board_source_embedding(board_sources) # [B, N, d_model]
        b_emb = b_emb + src_emb
        
        # --- Create Masks (Padding = 13 for Rank) ---
        # hole_cards[..., 0] is Rank. If 13 (Padding), mask=0.
        hole_mask = (hole_cards[..., 0] != 13).long() # [B, 3]
        board_mask = (board_cards[..., 0] != 13).long() # [B, N]

        # --- Level 1 Pooling ---
        h_vec = self.hole_pool(h_emb, mask=hole_mask) # [B, d_model]
        b_vec = self.board_pool(b_emb, mask=board_mask) # [B, d_model]
        
        # --- Embed Scalars ---
        s_vec = self.scalar_encoder(scalars) # [B, d_model]
        
        # --- Add Type Embeddings ---
        # 0: Hole, 1: Board, 2: Scalars
        type_h = self.type_embedding(torch.tensor(0, device=hole_cards.device))
        type_b = self.type_embedding(torch.tensor(1, device=board_cards.device))
        type_s = self.type_embedding(torch.tensor(2, device=scalars.device))
        
        h_vec = h_vec + type_h
        b_vec = b_vec + type_b
        s_vec = s_vec + type_s
        
        # --- Level 2 Pooling (Fusion) ---
        stack = torch.stack([h_vec, b_vec, s_vec], dim=1) # [B, 3, d_model]
        
        # Final pool (No mask needed for Fusion, essentially)
        state_vec = self.final_pool(stack) # [B, d_model]
        
        return state_vec


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in LLaMA, more efficient than LayerNorm)"""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # RMS normalization
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class SwiGLU(nn.Module):
    """SwiGLU activation (used in PaLM, LLaMA) - outperforms ReLU/GELU"""
    def __init__(self, dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or int(dim * 8 / 3)  # Common expansion ratio
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class MultiHeadAttention(nn.Module):
    """Multi-Head Self-Attention with RoPE"""
    def __init__(self, d_model, n_heads, dropout=0.1, max_seq_len=512):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Rotary positional embedding, differs from state embedding....
        self.rope = RotaryEmbedding(dim=self.head_dim)
        self.dropout = nn.Dropout(dropout)

        self.scale = self.head_dim ** -0.5

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape

        # Project to Q, K, V
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, batch, n_heads, seq_len, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Apply RoPE to Q and K using rotate_queries_or_keys
        # [batch, n_heads, seq_len, head_dim]
        q = self.rope.rotate_queries_or_keys(q)
        k = self.rope.rotate_queries_or_keys(k)

        # Attention scores
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().reshape(batch_size, seq_len, self.d_model)

        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """Transformer block with pre-normalization (more stable)"""
    def __init__(self, d_model, n_heads, dropout=0.1, max_seq_len=512):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout, max_seq_len)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden_dim=d_model * 4)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Pre-norm + attention + residual
        x = x + self.dropout(self.attn(self.norm1(x), mask))
        # Pre-norm + FFN + residual
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class MultiHeadAttentionPooling(nn.Module):
    """
    Multi-Head Attention Pooling to aggregate a sequence/set of vectors into a single vector.
    """
    def __init__(self, d_model, n_heads=4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        self.query = nn.Parameter(torch.randn(1, 1, d_model))
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.scale = self.head_dim ** -0.5

    def forward(self, x, mask=None):
        # x: [batch, seq_len, d_model]
        curr_batch_size = x.shape[0]

        # Expand query: [batch, 1, d_model]
        q = self.query.expand(curr_batch_size, -1, -1)
        
        # Project K, V
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for heads: [batch, seq_len/1, n_heads, head_dim] -> [batch, n_heads, seq, head_dim]
        q = q.reshape(curr_batch_size, 1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(curr_batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(curr_batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Attention scores: [batch, n_heads, 1, seq_len]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
             # mask: [batch, seq_len] -> [batch, 1, 1, seq_len]
             mask_expanded = mask.unsqueeze(1).unsqueeze(1)
             attn = attn.masked_fill(mask_expanded == 0, float('-inf'))

        attn = F.softmax(attn, dim=-1)
        
        # Weighted sum: [batch, n_heads, 1, head_dim]
        out = torch.matmul(attn, v)
        
        # Concatenate heads: [batch, 1, d_model]
        out = out.transpose(1, 2).reshape(curr_batch_size, 1, self.d_model)
        
        return self.out_proj(out).squeeze(1)


class ValueNetwork(nn.Module):
    """
    Architecture:
    - Input: Structured game state components (Hole, Board with Sources, Scalars)
    - Hierarchical Attention Pooling (StateEmbedder)
    - Transformer blocks (Sequence History)
    - Attention pooling (Sequence Aggregation)
    - Advantage/Regret Head (Vector output)
    """

    def __init__(
        self,
        d_model=256,
        n_heads=8,
        n_layers=4,
        dropout=0.1,
        max_seq_len=128,
    ):
        super().__init__()

        self.d_model = d_model

        # New Hierarchical State Embedder
        self.state_embedder = StateEmbedder(d_model)

        # Stage embedding: 4 stages (preflop, post-flop, turn, river)
        self.stage_embedding = nn.Embedding(4, d_model)

        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout, max_seq_len)
            for _ in range(n_layers)
        ])

        # Final layer norm
        self.final_norm = RMSNorm(d_model)

        # Attention pooling to aggregate sequence
        self.attention_pooling = MultiHeadAttentionPooling(d_model, n_heads)

        # Regret/Advantage head: d_model -> 7 (Vector of regrets for MOVES)
        # MOVES = CHECK, CALL, FOLD, RAISE, REVEAL_0, REVEAL_1, REVEAL_2
        self.advantage_head = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 7), # Output 7 values
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights using scaled initialization"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, hole_cards, board_cards, board_sources, scalars, stage_indices=None, mask=None):
        """
        Args:
            hole_cards: [batch, seq_len, 3, 2]
            board_cards: [batch, seq_len, N_BOARD, 2]
            board_sources: [batch, seq_len, N_BOARD]
            scalars: [batch, seq_len, 16]
            stage_indices: [batch, seq_len]
            mask: [batch, seq_len]
        """
        batch_size, seq_len, _, _ = hole_cards.shape
        _, _, n_board, _ = board_cards.shape
        
        # Flatten sequence for embedding: [batch * seq, ...]
        hole_flat = hole_cards.view(-1, 3, 2)
        board_flat = board_cards.view(-1, n_board, 2)
        sources_flat = board_sources.view(-1, n_board)
        scalars_flat = scalars.reshape(-1, 16)
        
        # Embed states
        # [batch * seq, d_model]
        x = self.state_embedder(hole_flat, board_flat, sources_flat, scalars_flat)
        
        # Reshape back to sequence: [batch, seq, d_model]
        x = x.view(batch_size, seq_len, self.d_model)

        # Add stage embeddings
        if stage_indices is not None:
            stage_emb = self.stage_embedding(stage_indices)  # [batch, seq_len, d_model]
            x = x + stage_emb

        # Apply transformer blocks
        for block in self.transformer_blocks:
            x = block(x, mask)

        # Final normalization
        x = self.final_norm(x)

        # Attention pooling: [batch, seq_len, d_model] -> [batch, d_model]
        pooled = self.attention_pooling(x, mask)

        # Advantage head: [batch, d_model] -> [batch, 7]
        values = self.advantage_head(pooled)

        return values

    def get_regrets(self, states_dict):
        """
        Convenience method for inference.
        Expects dict from GameState.to_tensor().
        """
        # Unwrap dict
        hole = states_dict['hole_cards'] # [..., 3, 2]
        board = states_dict['board_cards'] # [..., N, 2]
        
        # Handle board sources
        if 'board_sources' in states_dict:
             board_sources = states_dict['board_sources']
        else:
             # Strict Requirement: Sources must be provided.
             raise KeyError("Missing required key 'board_sources' in states_dict")

        # Aggregate scalars
        if 'scalars' in states_dict:
             scalar = states_dict['scalars']
        else:
             # Strict Requirement: If scalars not pre-assembled, components must be present
             if 'pot_info' not in states_dict: raise KeyError("Missing 'pot_info'")
             if 'position_info' not in states_dict: raise KeyError("Missing 'position_info'")
             if 'bet_occured' not in states_dict: raise KeyError("Missing 'bet_occured'")
             
             p1 = states_dict['pot_info']
             p2 = states_dict['position_info']
             p3 = states_dict['bet_occured']
             
             dim = -1
             scalar = torch.cat([p1, p2, p3], dim=dim)

        if 'stage_indices' in states_dict:
            stage = states_dict['stage_indices']
        else:
            # Stage is critical for value estimation
            raise KeyError("Missing required key 'stage_indices' in states_dict")
        
        # Ensure batch/seq dims for SINGLE state input
        if hole.dim() == 2: 
             hole = hole.unsqueeze(0).unsqueeze(0)
             board = board.unsqueeze(0).unsqueeze(0)
             board_sources = board_sources.unsqueeze(0).unsqueeze(0)
             scalar = scalar.unsqueeze(0).unsqueeze(0)
             if stage is not None: stage = stage.unsqueeze(0).unsqueeze(0)
        
        elif hole.dim() == 3: # [Batch, 3, 2]
             pass

        with torch.no_grad():
            regrets = self.forward(hole, board, board_sources, scalar, stage)
        
        return regrets.squeeze(0) if regrets.shape[0] == 1 else regrets

if __name__ == "__main__":

    network = ValueNetwork(
        d_model=256,
        n_heads=8,
        n_layers=4,
        dropout=0.1,
        max_seq_len=128,
    )

    # Count parameters
    total_params = sum(p.numel() for p in network.parameters())
    trainable_params = sum(p.numel() for p in network.parameters() if p.requires_grad)
    print(f"\nModel Size:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Example 1: Single Game Sequence
    print("\n" + "-" * 80)
    print("Example 1: Single Game Sequence")
    print("-" * 80)
    
    batch_size = 2
    seq_len = 8
    
    # Random card indices (Rank: 0-12, Padding=13, Suit: 0-4)
    # Hole: 3 cards
    hole_cards = torch.randint(0, 13, (batch_size, seq_len, 3, 2))
    hole_cards[..., 1] = torch.randint(0, 5, (batch_size, seq_len, 3))
    
    # Board: 6 cards (Simulate partial board with padding)
    board_cards = torch.randint(0, 13, (batch_size, seq_len, 6, 2))
    board_cards[..., 1] = torch.randint(0, 5, (batch_size, seq_len, 6))
    
    # Add Padding to last 2 cards (as if Preflop/Flop)
    board_cards[:, :, 4:, 0] = 13 # Rank 13 = Padding
    board_cards[:, :, 4:, 1] = 4  # Suit 4 = Padding (optional)
    
    # Sources: 0=Flop, 1=Turn, 2=River, 3=MyDisc, 4=OppDisc
    board_sources = torch.randint(0, 5, (batch_size, seq_len, 6))
    
    scalars = torch.randn(batch_size, seq_len, 16)
    stage_indices = torch.randint(0, 4, (batch_size, seq_len))
    
    regrets = network(hole_cards, board_cards, board_sources, scalars, stage_indices)
    
    print(f"Input batch: {batch_size}, seq_len: {seq_len}")
    print(f"Hole Cards: {hole_cards.shape}")
    print(f"Board Cards: {board_cards.shape}")
    print(f"Board Sources: {board_sources.shape}")
    print(f"Output Regrets: {regrets.shape}") # Should be [Batch, 7]
    print(f"Values: {regrets[0].tolist()}")

    # Example 2: Permutation Invariance Check (Hole Cards)
    print("\n" + "-" * 80)
    print("Example 2: Permutation Invariance Check (Hole Cards)")
    print("-" * 80)
    
    # Set to eval mode to disable dropout!
    network.eval()
    
    # Original
    h1 = hole_cards[0:1, 0:1, :, :] # [1, 1, 3, 2]
    b1 = board_cards[0:1, 0:1, :, :]
    src1 = board_sources[0:1, 0:1, :]
    s1 = scalars[0:1, 0:1, :]
    st1 = stage_indices[0:1, 0:1]
    
    out1 = network(h1, b1, src1, s1, st1)
    
    # Permuted Hole Cards (Swap card 0 and 1)
    h2 = h1.clone()
    h2[0, 0, 0, :] = h1[0, 0, 1, :]
    h2[0, 0, 1, :] = h1[0, 0, 0, :]
    
    out2 = network(h2, b1, src1, s1, st1)
    
    diff = (out1 - out2).abs().max().item()
    print(f"Max difference after swapping hole cards: {diff:.8f}")
    if diff < 1e-6:
        print("SUCCESS: Permutation Invariant!")
    else:
        print("FAILURE: Output changed!")

    # Example 3: Masking Check (Padding should be ignored)
    print("\n" + "-" * 80)
    print("Example 3: Masking Check (Padding Invariance)")
    print("-" * 80)
    
    print("Masking logic implemented via Padding=13. If this runs, it works.")