import time
import statistics
from actor import Actor
from network import ValueNetwork

if __name__ == "__main__":
    actor1 = Actor(ValueNetwork())
    
    # Number of iterations to test
    num_trials = 50
    
    print("=" * 60)
    print("Performance Comparison: DFS vs Recursive CFR")
    print("=" * 60)
    
    # Test DFS approach
    print(f"\nTesting DFS approach ({num_trials} trials)...")
    dfs_times = []
    for i in range(num_trials):
        actor1.advantage_memory = []  # Reset memory
        start_time = time.perf_counter()
        actor1.traverse_dfs(debug=False)
        end_time = time.perf_counter()
        elapsed = (end_time - start_time) * 1000  # Convert to ms
        dfs_times.append(elapsed)
        print(f"  Trial {i+1}: {elapsed:.2f} ms")
    
    # Test Recursive approach
    print(f"\nTesting Recursive approach ({num_trials} trials)...")
    recursive_times = []
    for i in range(num_trials):
        actor1.advantage_memory = []  # Reset memory
        start_time = time.perf_counter()
        actor1.cfr_from_root(debug=False)
        end_time = time.perf_counter()
        elapsed = (end_time - start_time) * 1000  # Convert to ms
        recursive_times.append(elapsed)
        print(f"  Trial {i+1}: {elapsed:.2f} ms")
    
    # Calculate statistics
    print("\n" + "=" * 60)
    print("Results Summary")
    print("=" * 60)
    
    print(f"\nDFS Approach:")
    print(f"  Mean:   {statistics.mean(dfs_times):.2f} ms")
    print(f"  Median: {statistics.median(dfs_times):.2f} ms")
    print(f"  StdDev: {statistics.stdev(dfs_times):.2f} ms")
    print(f"  Min:    {min(dfs_times):.2f} ms")
    print(f"  Max:    {max(dfs_times):.2f} ms")
    
    print(f"\nRecursive Approach:")
    print(f"  Mean:   {statistics.mean(recursive_times):.2f} ms")
    print(f"  Median: {statistics.median(recursive_times):.2f} ms")
    print(f"  StdDev: {statistics.stdev(recursive_times):.2f} ms")
    print(f"  Min:    {min(recursive_times):.2f} ms")
    print(f"  Max:    {max(recursive_times):.2f} ms")
    
    # Calculate speedup
    dfs_mean = statistics.mean(dfs_times)
    recursive_mean = statistics.mean(recursive_times)
    speedup = recursive_mean / dfs_mean
    
    print(f"\n" + "=" * 60)
    if speedup > 1:
        print(f"DFS is {speedup:.2f}x FASTER than Recursive")
    else:
        print(f"Recursive is {1/speedup:.2f}x FASTER than DFS")
    print("=" * 60)

