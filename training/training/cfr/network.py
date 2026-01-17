import torch
import torch.nn as nn

from config import NUM_MOVES


class CardEmbedder(nn.Module):
    """Embedds the cards, optimized through back prop"""
    def __init__(self):
        super().__init__()
        # Rank 14 --> 8; Suit 5 --> 4; Expressiveness = 16
        self.rank_embed = nn.Embedding(14, 8)
        self.suit_embed = nn.Embedding(5, 4)
        self.card_proj = nn.Linear(12, 16)

    def forward(self, card):
        ranks = self.rank_embed(card[..., 0])
        suits = self.suit_embed(card[..., 1])
        return self.card_proj(torch.cat([ranks, suits], dim=-1))


class ValueNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.card_embedder = CardEmbedder()

        # Input Dimensions: Hole: 48; Board: 96
        self.input_hole = nn.Linear(48, 64)
        self.input_board = nn.Linear(96, 64)

        # Input Dimension: State (Bet: 8; Pot: 6; Pos: 2) 16
        self.input_state = nn.Linear(16, 64)

        # Card Branch
        self.fc1_branch1 = nn.Linear(128, 192)
        self.fc2_branch1 = nn.Linear(192, 192)
        self.fc3_branch1 = nn.Linear(192, 64)

        # History Branch
        self.fc1_branch2 = nn.Linear(64, 64)

        # Merged Branch
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 64)
        self.output = nn.Linear(64, NUM_MOVES)

        # Values for network
        self.relu = nn.ReLU()

    def sing_forward(self, state_dict):
        # Embed Cards -> [B, 48] for hole; [B, 80] for board
        hole_embed = self.card_embedder(state_dict["hole_cards"]).flatten(0)
        board_embed = self.card_embedder(state_dict["board_cards"]).flatten(0)


        # Input into board
        x_hole = self.input_hole(hole_embed)
        x_board = self.input_board(board_embed) 

        # Travel through top branch
        x1_branch1 = self.relu(self.fc1_branch1(torch.cat([x_hole,  x_board], dim=-1)))
        x2_branch1 = self.relu(self.fc2_branch1(x1_branch1))
        x3_branch1 = self.relu(self.fc3_branch1(x2_branch1))

        # Input into bottom branch
        x_states = torch.cat([state_dict['bet_occured'], state_dict['pot_info'], state_dict['position_info']], dim=-1)
        x1_branch2 = self.input_state(x_states)
        x2_branch2 = self.fc1_branch2(x1_branch2)

        # Merge to Logits
        x = self.relu(self.fc1(torch.cat([x3_branch1, x2_branch2], dim=-1)))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))

        return x

    def get_regrets(self, state):
        """Gets the regrets for each action"""

        with torch.no_grad():
            logits = self.sing_forward(state).squeeze(0)

        return {action: logits[i].item() for i, action in enumerate(NUM_MOVES)}

if __name__ == "__main__":
    network = ValueNetwork()
