"""
Rewriting state code into vector representation

NEED to FLIP PLAYER 1 CARDS and PLAYER 2 CARDS Depending on Player
"""

## DEFINITIONS

# Key (1)
# Player 1 Cards (3)                0 --> 52    [Card0, Card1, Card2]
# Player 2 Cards (3)                0 --> 52    [Card0, Card1, Card2]
# Board Cards (4)                   0 --> 52    [Card0, Card1, Card2, Card3]
# Number Revealed Board Cards (1)   0 --> 3     [int]
# Dealer (2)                        0 --> 1     [0, 1]; [1, 0]
# Current Player (2)                0 --> 1     [0, 1]; [1, 0]
# Street (4)                        One-Hot     1, 2, 3, 4
# Pot Percentage (5)                0 --> 1     [float, float, float, float, float]
# History (16)                      0 --> 5     [Embedding]
# Pointers (8)                      int

## MOVEs
# 0 : "CHECK"
# 1 : "CALL"
# 2 : "FOLD" 
# 3 : "RAISE" : Amount = 100
# 4 : "REVEAL_0", 
# 5 : "REVEAL_1", 
# 6 : "REVEAL_2")
