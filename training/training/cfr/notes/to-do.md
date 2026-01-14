# Notes

## Resource Request Limits
1. We can request up to 448 CPU's and 8 H100 GPU 
1. Runtime is 1 day, so need to re-run each day

## Implementation
1. Need to figure out how to Encode History Best
1. Need to write training code for NN


## To-Do
1. Batch Forward Passes to GPU
    - Make CFR iterative non recursive
    - Make CFR run in parrallel (64 instances of Actor going through)
    - Move network onto GPU and make it stay on GPU

1. Accelerate game state files (Make significantly faster)
    - Move Game State to C++ and have communicate with python

## State-Drawing

