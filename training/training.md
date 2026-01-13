# Ethos

We want to accelerate data generation and training as fast as possible. This requires data generation to be highly parrallel and training to be done in batchs. Below outlines the training process.

# Control Flow
```mermaid
flowchart LR
    A([Start])
    A --> B1(State Gen 1)
    A --> B2(State Gen 2)
    A --> B3(...........)
    A --> B4(State Gen n)

    B1 --> F(Forward GPU Pass)
    B2 --> F
    B3 --> F
    B4 --> F

    F --> C1(State Gen 2)
    F --> C2(State Gen 2)
    F --> C3(........)
    F --> C4(State Gen n)
```

# Methodolgy
We will use Python Multiprocessing to allow our compiler to be highlt parralelized.