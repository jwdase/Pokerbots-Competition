# Notes

## Resource Request Limits
1. We can request up to 448 CPU's and 8 H100 GPU 
1. Runtime is 1 day, so need to re-run each day

## Implementation
1. Need to write training code for NN


## To-Do
A concrete recipe (what I’d implement first)

1. Switch to multiprocess, not threads for actors (Python GIL will bite hard if traversal is Python-heavy).
2. Each actor generates small batches (e.g., 256–2048 samples) and writes into a shared ring buffer.

Learner continuously trains:

1. If buffer has <X samples, sleep 1s, else pull large minibatches and do SGD steps
2. Every N learner steps (or every hour), publish weights:
3. learner saves state_dict into shared memory or a file

actors reload every K minutes / at episode boundaries

This is “industrial strength” and scales nicely.

## State-Drawing

