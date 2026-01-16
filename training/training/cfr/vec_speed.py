import time
import torch

import vector_state as S  # or whatever your file is named

def bench(n=20_000):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    s = S.gen_root(dealer=1, key=0)

    # Warmup
    for _ in range(10_000):
        mv = S.get_valid_moves(s)[0]
        s = S.make_move(s, mv)

    t0 = time.perf_counter()
    for _ in range(n):
        mv = S.get_valid_moves(s)[0]   # include legality cost
        s = S.make_move(s, mv)
    t1 = time.perf_counter()

    dt = t1 - t0
    print(f"{n/dt:,.0f} transitions/sec   (dt={dt:.3f}s)")

if __name__ == "__main__":
    bench()
