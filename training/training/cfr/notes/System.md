# System Design

## Multi Core
┌─────────────────────────────────────────────────────────────┐
│                      Main Process                            │
│  ┌─────────────────────────────────────────────────────┐    │
│  │              Shared Memory Pool                      │    │
│  │   (torch tensor in shared memory)                   │    │
│  └─────────────────────────────────────────────────────┘    │
│                           ▲                                  │
│           ┌───────────────┼───────────────┐                 │
│           │               │               │                  │
│     ┌─────┴─────┐   ┌─────┴─────┐   ┌─────┴─────┐          │
│     │  Actor 0  │   │  Actor 1  │   │ Actor 59  │  ...     │
│     │ (Process) │   │ (Process) │   │ (Process) │          │
│     └───────────┘   └───────────┘   └───────────┘          │
└─────────────────────────────────────────────────────────────┘

## Current System
```mermaid
flowchart TB
    Start([Start CFR Training]) --> Actor[Actor: cfr_from_root]

    Actor --> InitGame[Initialize GameState<br/>Deal cards<br/>Set stacks and blinds]

    InitGame --> Traverse[Traverse Game Tree<br/>traversing_player]

    Traverse --> CheckTerminal{Is Terminal State?}

    CheckTerminal -->|Yes: Fold| FoldReward[Return Reward<br/>Winner gets pot]
    CheckTerminal -->|Yes: Showdown| Ranking[Ranking Module<br/>best_holdem_hand_from_hole3_and_board]
    Ranking --> ShowdownReward[Return Reward<br/>Based on hand strength]

    CheckTerminal -->|No| GetMoves[GameState: get_valid_moves<br/>CHECK/CALL/FOLD/RAISE/REVEAL]

    GetMoves --> CheckPlayer{Current Player<br/>equals Traversing Player?}

    CheckPlayer -->|Yes: Explore all actions| ToTensor1[GameState: to_tensor<br/>Embed hole cards<br/>Embed board cards<br/>Encode pot info<br/>Encode position<br/>Encode bet history]

    ToTensor1 --> Network1[ValueNetwork: regret_matching<br/>CardEmbedder<br/>Two-branch architecture<br/>Output action values]

    Network1 --> RegretMatch1[Regret Matching<br/>Convert regrets to probabilities]

    RegretMatch1 --> ExploreAll[For each valid action<br/>Create child state<br/>Recursively traverse<br/>Collect value]

    ExploreAll --> MakeMove1[GameState: make_move<br/>Update stacks and pips<br/>Progress streets<br/>Reveal cards]

    MakeMove1 --> RecurseExplore[Recursive Traverse<br/>on child state]

    RecurseExplore --> CalcNode[Calculate node_value<br/>weighted by probabilities]

    CalcNode --> StoreAdvantage[Store in advantage_memory<br/>game_vec, action, value minus node_value]

    StoreAdvantage --> ReturnValue1[Return node_value<br/>up the tree]

    CheckPlayer -->|No: Sample action| ToTensor2[GameState: to_tensor<br/>Convert state to tensors]

    ToTensor2 --> Network2[ValueNetwork: regret_matching<br/>Get action probabilities]

    Network2 --> Sample[Sample action<br/>from probability distribution]

    Sample --> MakeMove2[GameState: make_move<br/>Apply action]

    MakeMove2 --> RecurseSample[Recursive Traverse<br/>on sampled child]

    RecurseSample --> ReturnValue2[Return utility value<br/>up the tree]

    FoldReward --> End([End of Iteration])
    ShowdownReward --> End
    ReturnValue1 --> End
    ReturnValue2 --> End

    End --> MemoryFull{More iterations?}
    MemoryFull -->|Yes| Actor
    MemoryFull -->|No| Train[Train Network<br/>using advantage_memory]

    Train --> UpdateActor[Update Actor's Network]
    UpdateActor --> NextIteration([Continue Training])

```

### Key Components

#### Actor (`actor.py`)
- **CFR Training Loop**: Manages the counterfactual regret minimization algorithm
- **Regret Matching**: Converts action regrets to probabilities
- **Memory Storage**: Accumulates training data as (state, action, advantage) tuples

#### GameState (`state.py`)
- **State Management**: Tracks cards, stacks, pips, betting rounds, streets
- **Move Validation**: Returns valid actions based on game rules
- **State Transitions**: Creates new states when actions are applied
- **Tensor Conversion**: Converts game state to neural network input format

#### ValueNetwork (`network.py`)
- **Card Embedding**: Learns optimal card representations
- **Two-Branch Architecture**: 
  - Branch 1: Card information (hole + board)
  - Branch 2: Game state (pot, position, betting)
- **Action Values**: Outputs regret values for each possible action

#### Ranking (`ranking.py`)
- **Hand Evaluation**: Determines poker hand strength at showdown
- **Winner Determination**: Compares hands to find winning player

## Goal System

```mermaid
flowchart TB
    subgraph CPUWorkers["400 CPU Workers (Parallel)"]
        direction TB
        CPU1[CPU Worker 1<br/>Iterative CFR Traverse]
        CPU2[CPU Worker 2<br/>Iterative CFR Traverse]
        CPU3[CPU Worker 3<br/>Iterative CFR Traverse]
        CPUDots[...]
        CPU400[CPU Worker 400<br/>Iterative CFR Traverse]
    end

    subgraph CPUProcess["Each CPU Process"]
        direction TB
        Init[Initialize Game State] --> Traverse[Run CFR Traverse<br/>Collect States]
        Traverse --> Counter{State Count<br/>== 30,000?}
        Counter -->|No| Continue[Continue Traversing<br/>Add States]
        Continue --> Traverse
        Counter -->|Yes| Batch[Create Batch of<br/>30,000 States]
    end

    subgraph LoadBalancer["Load Balancer"]
        direction LR
        Queue[State Batch Queue]
        Router[Round-Robin Router<br/>Distribute to 8 GPUs]
    end

    subgraph GPUCluster["8 GPU Workers"]
        direction TB
        GPU1[GPU 1<br/>Neural Network Inference]
        GPU2[GPU 2<br/>Neural Network Inference]
        GPU3[GPU 3<br/>Neural Network Inference]
        GPUDots[...]
        GPU8[GPU 8<br/>Neural Network Inference]
    end

    subgraph GPUProcess["Each GPU Process"]
        direction TB
        Receive[Receive State Batch<br/>30,000 States] --> Process[Run NN Forward Pass<br/>ValueNetwork.regret_matching]
        Process --> Actions[Generate Action<br/>Probabilities/Values]
        Actions --> SendBack[Send Actions Back<br/>to CPU Worker]
    end

    subgraph CPUContinue["CPU Continues"]
        direction TB
        ReceiveActions[Receive Actions<br/>from GPU] --> ApplyActions[Apply Actions<br/>to Game States]
        ApplyActions --> CheckTerm{Terminal<br/>State?}
        CheckTerm -->|Yes| AddNew[Add New States<br/>Start New Game]
        CheckTerm -->|No| ContinueGame[Continue Game Tree<br/>Traversal]
        AddNew --> NewCounter{Batch<br/>Full?}
        ContinueGame --> NewCounter
        NewCounter -->|Yes| SendAgain[Send Next Batch<br/>to GPU]
        NewCounter -->|No| KeepCollecting[Keep Collecting<br/>States]
    end

    CPUWorkers -->|Each CPU runs| CPUProcess
    Batch --> Queue
    Queue --> Router
    Router -->|Distribute| GPUCluster
    GPUCluster -->|Each GPU runs| GPUProcess
    SendBack --> ReceiveActions
    SendAgain --> Queue
    KeepCollecting --> ContinueGame

    style CPUWorkers fill:#e1f5ff
    style GPUCluster fill:#ffe1f5
    style LoadBalancer fill:#fff5e1
    style CPUProcess fill:#e1ffe1
    style GPUProcess fill:#ffe1e1
    style CPUContinue fill:#e1ffe1
```

### Distributed Training Architecture

#### Overview
- **400 CPU Workers**: Run in parallel, each executing iterative CFR traverse
- **Batch Size**: 30,000 states per batch
- **8 GPU Workers**: Handle neural network inference
- **Load Balancing**: Round-robin distribution across GPUs

#### CPU Worker Flow
1. **Initialize**: Start new game state
2. **Traverse**: Run CFR traverse, collecting states
3. **Batch**: Accumulate until 30,000 states reached
4. **Send**: Submit batch to load balancer
5. **Wait**: Receive action probabilities from GPU
6. **Continue**: Apply actions, continue traversal
7. **Terminal**: When game ends, add new states and repeat

#### GPU Worker Flow
1. **Receive**: Get batch of 30,000 states from queue
2. **Process**: Run neural network forward pass
3. **Compute**: Generate action values via `regret_matching`
4. **Return**: Send action probabilities/values back to CPU

#### Load Balancer
- **Queue**: Manages incoming state batches from 400 CPUs
- **Router**: Distributes batches across 8 GPUs using round-robin
- **Ensures**: Even load distribution and GPU utilization

#### Scalability Benefits
- **Parallel Exploration**: 400 CPUs explore different parts of game tree simultaneously
- **GPU Efficiency**: Batch inference (30,000 states) maximizes GPU throughput
- **Continuous Training**: CPUs never idle - always collecting or processing states
- **Load Distribution**: 8 GPUs handle inference from 400 workers (~50 CPUs per GPU)