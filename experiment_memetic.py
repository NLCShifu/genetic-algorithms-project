"""
Experimental memetic EA for the asymmetric TSP (separate from r0927848.py).

Ideas tested here:
    - fast local search: Or-opt (move 1-3 cities, keep direction) + 2-opt with
      forward/backward prefix sums, O(1) move evaluation, first improvement,
      run until no improving move is left
    - small population (MU tours), every child gets the local search
    - children from OX crossover or from a double-bridge perturbation
      (A B C D -> A C B D, keeps direction, changes only 4 edges)
    - steady-state replacement of the worst tour, no duplicate lengths
    - light restart when the best has not improved for a while: keep the best,
      perturb all others with a few double bridges + local search
    - inf distances replaced by a large finite number inside the search

Run:
    .venv/bin/python experiment_memetic.py tour500.csv [seconds] [seed]
"""

import sys
import time

import numpy as np
from numba import njit

MU = 40  # population size
LAMBDA = 40  # children per generation
P_CROSSOVER = 0.5  # otherwise double-bridge perturbation of one parent
K_TOURNAMENT = 3
STALL_GENS = 30  # generations without best improvement before a restart
RESTART_BRIDGES = 3  # double bridges per individual at a restart
GREEDY_NOISE = 0.1  # chance to take the 2nd nearest city in randomized greedy


# =====================================================================
# Basic tour helpers (tours contain all n cities, cyclic)
# =====================================================================
@njit(cache=True)
def tour_length(t, D):
    n = t.shape[0]
    s = 0.0
    for i in range(n):
        s += D[t[i], t[(i + 1) % n]]
    return s


@njit(cache=True)
def rotate_to_zero(t):
    n = t.shape[0]
    z = 0
    for i in range(n):
        if t[i] == 0:
            z = i
            break
    out = np.empty(n, np.int64)
    for i in range(n):
        out[i] = t[(z + i) % n]
    return out


@njit(cache=True)
def randomized_greedy(D, start, noise):
    n = D.shape[0]
    t = np.empty(n, np.int64)
    vis = np.zeros(n, np.bool_)
    t[0] = start
    vis[start] = True
    for j in range(1, n):
        c = t[j - 1]
        b1 = -1
        b2 = -1
        for k in range(n):
            if vis[k]:
                continue
            if b1 == -1 or D[c, k] < D[c, b1]:
                b2 = b1
                b1 = k
            elif b2 == -1 or D[c, k] < D[c, b2]:
                b2 = k
        nxt = b1
        if b2 != -1 and np.random.random() < noise:
            nxt = b2
        t[j] = nxt
        vis[nxt] = True
    return rotate_to_zero(t)


# =====================================================================
# Local search
# =====================================================================
@njit(cache=True)
def or_opt_pass(t, D):
    """Move a segment of 1-3 cities to the best-found place (first improvement)."""
    n = t.shape[0]
    improved = False
    for L in range(1, 4):
        i = 0
        while i < n:
            a = t[(i - 1) % n]
            s0 = t[i % n]
            s1 = t[(i + L - 1) % n]
            b = t[(i + L) % n]
            removed_gain = D[a, s0] + D[s1, b] - D[a, b]
            if removed_gain > 1e-9:
                for off in range(L, n - 1):
                    j = (i + off) % n
                    x = t[j]
                    y = t[(j + 1) % n]
                    if removed_gain - (D[x, s0] + D[s1, y] - D[x, y]) > 1e-9:
                        # rebuild: rest (starting after the segment), insert segment after x
                        out = np.empty(n, np.int64)
                        k = 0
                        pos = off - L  # index of x in `rest`
                        for m in range(pos + 1):
                            out[k] = t[(i + L + m) % n]
                            k += 1
                        for m in range(L):
                            out[k] = t[(i + m) % n]
                            k += 1
                        for m in range(pos + 1, n - L):
                            out[k] = t[(i + L + m) % n]
                            k += 1
                        t[:] = out
                        improved = True
                        break
            i += 1
    return improved


@njit(cache=True)
def two_opt_pass(t, D):
    """Reverse a segment; asymmetric cost via forward/backward prefix sums."""
    n = t.shape[0]
    improved = False
    fwd = np.zeros(n)
    bwd = np.zeros(n)
    for k in range(1, n):
        fwd[k] = fwd[k - 1] + D[t[k - 1], t[k]]
        bwd[k] = bwd[k - 1] + D[t[k], t[k - 1]]
    for i in range(1, n - 1):
        for j in range(i + 1, n):
            a = t[i - 1]
            b = t[i]
            c = t[j]
            d = t[(j + 1) % n]
            delta = (
                D[a, c] + D[b, d] - D[a, b] - D[c, d]
                + (bwd[j] - bwd[i]) - (fwd[j] - fwd[i])
            )
            if delta < -1e-9:
                lo = i
                hi = j
                while lo < hi:
                    tmp = t[lo]
                    t[lo] = t[hi]
                    t[hi] = tmp
                    lo += 1
                    hi -= 1
                improved = True
                for k in range(1, n):
                    fwd[k] = fwd[k - 1] + D[t[k - 1], t[k]]
                    bwd[k] = bwd[k - 1] + D[t[k], t[k - 1]]
    return improved


@njit(cache=True)
def local_search(t, D):
    while True:
        a = or_opt_pass(t, D)
        b = two_opt_pass(t, D)
        if not (a or b):
            break
    return rotate_to_zero(t)


# =====================================================================
# Variation
# =====================================================================
@njit(cache=True)
def double_bridge(t):
    """A B C D -> A C B D (directions kept, 4 edges changed)."""
    n = t.shape[0]
    cuts = np.sort(np.random.choice(np.arange(1, n), 3, replace=False))
    i, j, k = cuts[0], cuts[1], cuts[2]
    out = np.empty(n, np.int64)
    p = 0
    for m in range(0, i):
        out[p] = t[m]
        p += 1
    for m in range(j, k):
        out[p] = t[m]
        p += 1
    for m in range(i, j):
        out[p] = t[m]
        p += 1
    for m in range(k, n):
        out[p] = t[m]
        p += 1
    return out


@njit(cache=True)
def order_crossover(p1, p2):
    n = p1.shape[0]
    a = np.random.randint(0, n)
    b = np.random.randint(0, n)
    if a > b:
        a, b = b, a
    child = np.full(n, -1, np.int64)
    used = np.zeros(n, np.bool_)
    for m in range(a, b + 1):
        child[m] = p1[m]
        used[p1[m]] = True
    pos = (b + 1) % n
    for m in range(n):
        c = p2[(b + 1 + m) % n]
        if not used[c]:
            child[pos] = c
            pos = (pos + 1) % n
    return child


@njit(cache=True)
def tournament(lengths, k):
    mu = lengths.shape[0]
    best = np.random.randint(0, mu)
    for _ in range(k - 1):
        c = np.random.randint(0, mu)
        if lengths[c] < lengths[best]:
            best = c
    return best


@njit(cache=True)
def seed_numba(seed):
    np.random.seed(seed)


# =====================================================================
# Main loop
# =====================================================================
def run(csv_path, time_limit=300.0, seed=0, verbose=True):
    t_start = time.time()
    np.random.seed(seed)
    seed_numba(seed)

    D_true = np.loadtxt(csv_path, delimiter=",")
    n = D_true.shape[0]
    D = D_true.copy()
    finite = np.isfinite(D)
    D[~finite] = 10.0 * D[finite].max()

    # --- initial population: randomized greedy from different starts + LS
    starts = np.random.permutation(n)
    pop = np.empty((MU, n), np.int64)
    lengths = np.empty(MU)
    for i in range(MU):
        noise = 0.0 if i == 0 else GREEDY_NOISE
        t = randomized_greedy(D, starts[i % n], noise)
        t = local_search(t, D)
        pop[i] = t
        lengths[i] = tour_length(t, D)

    best_len = lengths.min()
    best_tour = pop[np.argmin(lengths)].copy()
    gen = 0
    stall = 0
    restarts = 0
    last_print = time.time()
    if verbose:
        print(f"[{time.time() - t_start:6.1f}s] init done, best {best_len:.1f}", flush=True)

    while time.time() - t_start < time_limit:
        gen += 1
        for _ in range(LAMBDA):
            if np.random.random() < P_CROSSOVER:
                p1 = pop[tournament(lengths, K_TOURNAMENT)]
                p2 = pop[tournament(lengths, K_TOURNAMENT)]
                child = order_crossover(p1, p2)
            else:
                child = double_bridge(pop[tournament(lengths, K_TOURNAMENT)])
            child = local_search(child, D)
            cl = tour_length(child, D)

            worst = np.argmax(lengths)
            duplicate = np.any(np.abs(lengths - cl) < 1e-6)
            if cl < lengths[worst] and not duplicate:
                pop[worst] = child
                lengths[worst] = cl

        if lengths.min() < best_len - 1e-9:
            best_len = lengths.min()
            best_tour = pop[np.argmin(lengths)].copy()
            stall = 0
        else:
            stall += 1

        # --- light restart: keep the best, perturb + polish the others
        if stall >= STALL_GENS:
            b = np.argmin(lengths)
            for i in range(MU):
                if i == b:
                    continue
                t = pop[i]
                for _ in range(RESTART_BRIDGES):
                    t = double_bridge(t)
                t = local_search(t, D)
                pop[i] = t
                lengths[i] = tour_length(t, D)
            stall = 0
            restarts += 1

        if verbose and time.time() - last_print > 15:
            print(f"[{time.time() - t_start:6.1f}s] gen {gen:5d}  best {best_len:.1f}  "
                  f"mean {lengths.mean():.1f}  restarts {restarts}", flush=True)
            last_print = time.time()

    real = tour_length(best_tour, D_true)
    return real, best_tour, gen, restarts, time.time() - t_start


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "tour500.csv"
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 300.0
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    length, tour, gens, restarts, elapsed = run(path, seconds, seed)
    assert sorted(tour.tolist()) == list(range(len(tour))), "invalid tour"
    print(f"\nRESULT {path}: best tour length {length:.2f} | generations {gens} | "
          f"restarts {restarts} | time {elapsed:.1f}s")
