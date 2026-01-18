def propagate_values(value, children_dict, policy_dict):
    parents, pending = build_dependency_maps(children_dict)
    ready = [k for k, cnt in pending.items() if cnt == 0]

    while ready:
        node_key = ready.pop()
        # compute value if node has children
        children = children_dict.get(node_key)
        if children:
            if isinstance(children, int):
                children = [children]
            node_val = 0
            values = torch.zeros(NUM_MOVES)
            for i_action, prob, child_key in zip(
                ALL_MOVES, policy_dict[node_key], children
            ):
                if child_key == 0:
                    continue
                node_val += prob * value[child_key]
                values[i_action] = value[child_key]
            value[node_key] = node_val

        # notify parents
        for parent in parents.get(node_key, []):
            pending[parent] -= 1
            if pending[parent] == 0:
                ready.append(parent)

def calc_regrets(self, value, frontier, children_dict, policy_dict, key, roots):
        """
        Once a forward pass has been completed, we use this code to update regrets
        in our network and further sample. Reference run_batch_data_gen to get an
        idea about what the variables are

        If a node has no children, it is a Decision Node, and we use the policy calculated
        from the forward pass to sample a move (Call it Node Future-1). Then we go through all 
        potential moves we can take from (Future-1) add them to our frontier for next frontier pass

        If a node has children, we check if it's children are complete, if complete we merge the node, 
        otherwise we do not and continue to wait untill that node is complete
        """

        # Denotes Completed roots
        completed = []

        # DFS does value update
        for root in roots:
            # Perform a DFS to merge values
            for node_key in self.dfs_preorder(children_dict, root, value, policy_dict):
                # Get constants for our node
                children = children_dict.get(node_key, None)

                current_node = frontier[node_key]
                
                # If no children, then apply pi and perform sampling from there
                if children is None:
                    key += 1

                    # Sample our action, and make move
                    i_action = self.apply_policy(policy_dict[node_key])
                    sample_from_all = make_move(current_node, i_action, key)
                    children_dict[node_key] = [key]
                    frontier[key] = sample_from_all

                    # Generate all samples from next node
                    new_game_key = key
                    key_ref = [0] * NUM_MOVES

                    for i_action in get_valid_moves(sample_from_all):
                        key += 1

                        # Places new game in move query and saves keys
                        new_game = make_move(sample_from_all, i_action, key)
                        frontier[key] = new_game
                        key_ref[i_action] = key

                    children_dict[new_game_key] = key_ref

                # If children, then check if all has values, if true perform regret
                else:
                    children_done = True

                    for child in children:
                        if child == 0:
                            continue
                        if child not in value:
                            children_done = False
                            break
                    
                    # Perform regret calculation
                    if children_done:
                        node_val = 0
                        values = torch.zeros(NUM_MOVES)

                        # Updates regrets
                        for i_action, prob, child_key in zip(
                            ALL_MOVES, policy_dict[node_key], children_dict[node_key]
                        ):
                            if child_key == 0:
                                continue

                            # Otherwise assign values for children
                            node_val += (prob * value[child_key])
                            values[i_action] = value[child_key]

                        self.advantage_memory.append(
                            (current_node, torch.clamp(values - node_val, min=0.))
                        )

                        # Store this node's value for parent
                        value[node_key] = node_val
                        if node_key == root:
                            completed.append(root)

        # Remove completed roots
        for root in completed:
            roots.remove(root)

        return value, children_dict, policy_dict, key, roots