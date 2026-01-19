# Brief Explination of Tree Traversal

## Function: Run Batch Data Gen
Encapsulates all the functions that 

### Function: Collect Batches
Takes nodes from the stack (which contains all nodes we would like to run a policy on)

- If node is terminal add to value network
- If node is a traversor node, add node to dict of nodes and sample all actions form there, add those nodes to the stack

Regardless, it moves that node from the **stack** to the **frontier**. 

### Function: Run Inference
Takes in the frontier, runs a policy on the frontier and adds that policy to the game state node.

### Function: Propogate Values
Takes in a list of ready nodes. A node is ready if 

1. It needs to use the policy to find it's child (non-traverser)
1. It's children all have values assigned (traverer)

If the node **is not** the traversor:
1. If the node has a child, we assign the child's value to the node and remove the child from memory as it no longer has references. In addition, if it is a root node, we also remove itself.
1. If the node does not have a child, we use the policy to sample a move, and then put the child in the stack. 

If the node **is** the traverser
1. We loop over children, compute regret for each action and then put that in the advantage_memory. In addition, we remove the child from memory. 
