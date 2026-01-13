# Reviewing CFR Implementation

# Control Flow of Data
```mermaid

flowchart TB
A(Start Iteration) --> |Sample Trajectory| B1(Random 1)
A --> |X| B2(Random 2)
A --> |X| B3(Random 3)

B1 --> |A1| C1(Move 1)
B1 --> |A2| C2(Move 2)
C1 --> D1(Terminal)
C2 --> D2(Terminal)

D1 --> |Return Reward| C1
D2 --> |Return Reward| C2
```

# Regret Calculation

## How Utility is passed
- From the terminal node, we return the utility of taking each action to the previous node
- From non-terminal nodes, we return the utility of each state we end up during out specific policy

## How Regret is passed
- At each point we calculate regret for each action

$$
\begin{align*}
    r(I, A) = u(I, A) - \sum_a \sigma(I, a)u(I, a)
\end{align*}
$$

# Network Framework
$$
\begin{align*}
    V_\theta : I \rightarrow \mathbb{R}^{A(I)} 
\end{align*}
$$

# Bot Structure
## GameState Intrinsic
- What is terminal?
- Who wins?
- What is the payoff?
- What actions are legal?
- Advancing the state

No learning. No networks. No randomness (except chance nodes).

##  Actor — CFR logic

Responsible for:
- Traversal (recursive CFR / MCCFR)
- Sampling actions from strategies
- Calling the value network
- Accumulating regrets

Actor asks the GameState questions, it does not answer them.

## Network — function approximation
Responsible for:
- Mapping information sets → vectors