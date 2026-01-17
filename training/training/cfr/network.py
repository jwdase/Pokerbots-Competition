import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from config import MOVES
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
    def __init__(self, emb_dim=64):
        super().__init__()
        # 3 x 16 + 4 x 16 + 1 + 1 + 1 + 2 = 117
        self.state_proj = nn.Linear(117, emb_dim)

    def forward(self, state_info):
        return self.state_proj(state_info)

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


class AttentionPooling(nn.Module):
    """Learnable attention pooling to aggregate sequence into single vector"""
    def __init__(self, d_model):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model))
        self.key_proj = nn.Linear(d_model, d_model, bias=False)
        self.value_proj = nn.Linear(d_model, d_model, bias=False)
        self.scale = d_model ** -0.5

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        batch_size = x.shape[0]

        # Expand query for batch
        q = self.query.expand(batch_size, -1, -1)  # [batch, 1, d_model]
        k = self.key_proj(x)  # [batch, seq_len, d_model]
        v = self.value_proj(x)  # [batch, seq_len, d_model]

        # Compute attention weights
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [batch, 1, seq_len]
        attn = F.softmax(attn, dim=-1)

        # Weighted sum
        out = torch.matmul(attn, v)  # [batch, 1, d_model]
        return out.squeeze(1)  # [batch, d_model]


class ValueNetwork(nn.Module):
    """
    Architecture:
    - Input: Sequence of game states [batch, seq_len, state_dim=117]
    - State embedding + Stage embedding + RoPE (rotary-embedding-torch)
    - Transformer blocks (Multi-Head Attention + SwiGLU FFN)
    - Attention pooling (learnable aggregation)
    - Value head (scalar output)

    Hyperparameters:
    - d_model: 128 (embedding dimension)
    - n_heads: 4 (attention heads)
    - n_layers: 2-3 (transformer blocks)
    - dropout: 0.1
    """

    def __init__(
        self,
        state_dim=117,
        d_model=128,
        n_heads=4,
        n_layers=2,
        dropout=0.1,
        max_seq_len=128,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.d_model = d_model

        # State embedding: 117-dim -> d_model
        self.state_embedding = nn.Linear(state_dim, d_model)

        # Stage embedding: 4 stages (preflop, post-flop, turn, river)
        # 0: preflop, 1: post-flop (after discard), 2: turn, 3: river
        self.stage_embedding = nn.Embedding(4, d_model)

        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout, max_seq_len)
            for _ in range(n_layers)
        ])

        # Final layer norm
        self.final_norm = RMSNorm(d_model)

        # Attention pooling to aggregate sequence
        self.attention_pooling = AttentionPooling(d_model)

        # Value head: d_model -> 1 (scalar value)
        self.value_head = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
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

    def forward(self, states, stage_indices=None, mask=None):
        """
        Forward pass

        Args:
            states: [batch, seq_len, state_dim=117] - Sequence of game states
            stage_indices: [batch, seq_len] - Stage indices (0=preflop, 1=post-flop, 2=turn, 3=river)
                          If None, assumes all states are from the same stage
            mask: [batch, seq_len] - Attention mask (1=attend, 0=ignore)

        Returns:
            value: [batch, 1] - Scalar value estimate
        """
        batch_size, seq_len, _ = states.shape

        # Embed states
        x = self.state_embedding(states)  # [batch, seq_len, d_model]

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
        pooled = self.attention_pooling(x)

        # Value head: [batch, d_model] -> [batch, 1]
        value = self.value_head(pooled)

        return value

    def get_value(self, states, stage_indices=None):
        """Convenience method for inference"""
        with torch.no_grad():
            value = self.forward(states, stage_indices)
        return value.item() if value.numel() == 1 else value.squeeze(-1)

if __name__ == "__main__":

    network = ValueNetwork(
        state_dim=117,
        d_model=128,
        n_heads=4,
        n_layers=2,
        dropout=0.1,
        max_seq_len=128,
    )

    # Count parameters
    total_params = sum(p.numel() for p in network.parameters())
    trainable_params = sum(p.numel() for p in network.parameters() if p.requires_grad)
    print(f"\nModel Size:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Model size: ~{total_params * 4 / 1024:.2f} KB (float32)")

    # Example 1: Single state (batch=1, seq_len=1)
    print("\n" + "-" * 80)
    print("Example 1: Single State")
    print("-" * 80)
    state = torch.randn(1, 1, 117)  # [batch=1, seq_len=1, state_dim=117]
    stage_idx = torch.tensor([[1]])  # Post-flop stage
    value = network(state, stage_idx)
    print(f"Input shape: {state.shape}")
    print(f"Stage: {stage_idx.item()} (1=post-flop)")
    print(f"Output value: {value.item():.4f}")

    # Example 2: Sequence of states (batch=1, seq_len=8)
    print("\n" + "-" * 80)
    print("Example 2: Sequence of States (Full Game History)")
    print("-" * 80)
    batch_size = 1
    seq_len = 8
    states_seq = torch.randn(batch_size, seq_len, 117)
    # Stage indices: [preflop, preflop, post-flop, post-flop, turn, turn, river, river]
    stage_indices = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3]])
    value_seq = network(states_seq, stage_indices)
    print(f"Input shape: {states_seq.shape}")
    print(f"Stages: {stage_indices.squeeze().tolist()}")
    print(f"  0=preflop, 1=post-flop, 2=turn, 3=river")
    print(f"Output value: {value_seq.item():.4f}")

    # Example 3: Batch processing
    print("\n" + "-" * 80)
    print("Example 3: Batch Processing (Multiple Games)")
    print("-" * 80)
    batch_size = 4
    seq_len = 6
    states_batch = torch.randn(batch_size, seq_len, 117)
    stage_indices_batch = torch.tensor([
        [0, 0, 1, 1, 2, 2],  # Game 1
        [0, 1, 1, 2, 2, 3],  # Game 2
        [0, 0, 0, 1, 1, 2],  # Game 3
        [0, 1, 2, 2, 3, 3],  # Game 4
    ])
    values_batch = network(states_batch, stage_indices_batch)
    print(f"Input shape: {states_batch.shape}")
    print(f"Output values shape: {values_batch.shape}")
    print(f"Values: {values_batch.squeeze().tolist()}")

    # Example 4: Without stage indices (assumes same stage)
    print("\n" + "-" * 80)
    print("Example 4: Without Stage Indices")
    print("-" * 80)
    states_no_stage = torch.randn(2, 4, 117)
    values_no_stage = network(states_no_stage)
    print(f"Input shape: {states_no_stage.shape}")
    print(f"Stage indices: None (no stage embeddings added)")
    print(f"Output values: {values_no_stage.squeeze().tolist()}")

    # Example 5: Inference with get_value()
    print("\n" + "-" * 80)
    print("Example 5: Inference with get_value() method")
    print("-" * 80)
    single_state = torch.randn(1, 5, 117)
    single_stage = torch.tensor([[0, 0, 1, 1, 2]])
    value_inference = network.get_value(single_state, single_stage)
    print(f"Input shape: {single_state.shape}")
    print(f"Output (scalar): {value_inference:.4f}")

    