"""
Recombination benchmark for r0927848.

Runs YOUR algorithm (class r0927848 from r0927848.py, unchanged) and only
switches the recombination operator. Everything else (selection, mutation,
elimination, convergence check, optimize loop and its default parameters)
is inherited as-is.

Variants tested (book: Eiben & Smith, section 4.5.2, p. 70-74):
    current_ox - your current recombination in r0927848.py, called directly (no changes)
    ox         - Order crossover, book version (two random cut points)
    pmx        - Partially Mapped Crossover (Whitley's definition)
    edge       - Edge-3 crossover (edge table, common edges first, shortest list next)
    cx         - Cycle crossover (alternate cycles from P1 and P2)

All variants use the same pairing as your code: parents (0,1), (2,3), ...
and make one child per pair with P1 = first parent of the pair.

For run i every variant uses seed i, so all variants start from the same
initial population.

The real Reporter is replaced by a silent one with the same 300 s time limit,
so r0927848.csv is not overwritten and no time is spent writing files.

Run:
    .venv/bin/python test_recombination.py              # tour50.csv
    .venv/bin/python test_recombination.py tour250.csv  # other instance
"""

import sys
import time

import numpy as np

import r0927848 as ea

CSV_PATH = "./tour50.csv"
N_RUNS = 10

VARIANTS = ["current_ox", "ox", "pmx", "edge", "cx"]


# =====================================================================
# Recombination operators from the book (one child per call)
# Chromosomes are permutations of the cities 1 .. L (city 0 is implicit).
# =====================================================================
def _position_index(parent):
    """pos[city] = index of city in parent."""
    pos = np.empty(parent.shape[0] + 1, dtype=np.int64)
    pos[parent] = np.arange(parent.shape[0])
    return pos


def order_crossover(p1, p2):
    """
    Order crossover (book version).
    1. Choose two crossover points at random, copy the segment of P1.
    2. Starting from the second crossover point in P2, copy the remaining
       unused cities in the order they appear in P2, wrapping around.
    """
    L = p1.shape[0]
    cut1, cut2 = sorted(np.random.choice(L, 2, replace=False))
    child = np.full(L, -1, dtype=np.int64)
    child[cut1 : cut2 + 1] = p1[cut1 : cut2 + 1]
    used = set(p1[cut1 : cut2 + 1])

    insert_pos = (cut2 + 1) % L
    for k in range(L):
        city = p2[(cut2 + 1 + k) % L]
        if city not in used:
            child[insert_pos] = city
            insert_pos = (insert_pos + 1) % L
    return child


def pmx_crossover(p1, p2):
    """
    Partially Mapped Crossover (Whitley's definition).
    1. Choose two crossover points at random, copy the segment of P1.
    2-5. For each city i in P2's segment that was not copied: look which city j
       P1 put at its place, find j's position in P2; while that position is
       inside the segment, follow the mapping again. Put i there.
    6. Fill the remaining positions from P2.
    """
    L = p1.shape[0]
    cut1, cut2 = sorted(np.random.choice(L, 2, replace=False))
    child = np.full(L, -1, dtype=np.int64)
    child[cut1 : cut2 + 1] = p1[cut1 : cut2 + 1]
    seg_p1 = set(p1[cut1 : cut2 + 1])
    pos_p2 = _position_index(p2)

    for idx in range(cut1, cut2 + 1):
        i = p2[idx]
        if i in seg_p1:
            continue
        pos = idx
        while cut1 <= pos <= cut2:
            j = p1[pos]  # city that took this place in the child
            pos = pos_p2[j]  # where j sits in P2
        child[pos] = i

    empty = child == -1
    child[empty] = p2[empty]
    return child


def edge_crossover(p1, p2):
    """
    Edge-3 crossover (Whitley), one child.
    The edge table is built on the full tours (city 0 included, as tours are
    cycles 0 -> chromosome -> 0) and the child is built starting from city 0,
    so it can be stored back without city 0.

    1. Construct the edge table (count 2 = common edge, '+' in the book).
    2-3. Start element (city 0), current_element = entry.
    4. Remove all references to current_element from the table.
    5. Pick a common edge if there is one, otherwise the neighbour with the
       shortest list, ties split at random.
    6. If the list is empty, try to extend the other end of the child,
       otherwise choose a new (unused) city at random.
    """
    t1 = np.concatenate(([0], p1))
    t2 = np.concatenate(([0], p2))
    n = t1.shape[0]

    # 1. Edge table: table[city] = {neighbour: count}
    table = {city: {} for city in range(n)}
    for t in (t1, t2):
        for idx in range(n):
            a, b = t[idx], t[(idx + 1) % n]
            table[a][b] = table[a].get(b, 0) + 1
            table[b][a] = table[b].get(a, 0) + 1

    def remove_refs(city):
        for nb in table[city]:
            table[nb].pop(city, None)

    unused = set(range(n))
    child = [0]
    unused.discard(0)
    remove_refs(0)
    current = 0

    def open_neighbours(city):
        # Only neighbours that are not in the child yet (the list of an
        # element already in the child is not cleaned up afterwards).
        return {nb: cnt for nb, cnt in table[city].items() if nb in unused}

    while unused:
        options = open_neighbours(current)
        if options:
            common = [nb for nb, cnt in options.items() if cnt == 2]
            if common:
                nxt = common[np.random.randint(len(common))]
            else:
                lengths = {nb: len(table[nb]) for nb in options}
                shortest = min(lengths.values())
                ties = [nb for nb, ln in lengths.items() if ln == shortest]
                nxt = ties[np.random.randint(len(ties))]
        elif open_neighbours(child[0]):
            # Extend at the other end: reverse the child and continue from there.
            child.reverse()
            current = child[-1]
            continue
        else:
            pool = list(unused)
            nxt = pool[np.random.randint(len(pool))]

        child.append(nxt)
        unused.discard(nxt)
        remove_refs(nxt)
        current = nxt

    # Rotate so city 0 is first again (child may have been reversed), then drop it.
    child = np.asarray(child, dtype=np.int64)
    zero = int(np.flatnonzero(child == 0)[0])
    child = np.concatenate((child[zero:], child[:zero]))
    return child[1:]


def cycle_crossover(p1, p2):
    """
    Cycle crossover.
    Split the positions into cycles (P1 -> same position in P2 -> that
    city's position in P1 -> ...), then take alternate cycles from P1 and P2.
    """
    L = p1.shape[0]
    pos_p1 = _position_index(p1)
    child = np.full(L, -1, dtype=np.int64)
    visited = np.zeros(L, dtype=bool)

    cycle_nr = 0
    for start in range(L):
        if visited[start]:
            continue
        cycle = []
        pos = start
        while not visited[pos]:
            visited[pos] = True
            cycle.append(pos)
            pos = pos_p1[p2[pos]]
        source = p1 if cycle_nr % 2 == 0 else p2
        child[cycle] = source[cycle]
        cycle_nr += 1
    return child


OPERATORS = {
    "ox": order_crossover,
    "pmx": pmx_crossover,
    "edge": edge_crossover,
    "cx": cycle_crossover,
}


# =====================================================================
# Silent reporter: same interface and time limit as Reporter.Reporter
# =====================================================================
class SilentReporter:
    def __init__(self, allowed_time=300):
        self.allowedTime = allowed_time
        self.startTime = time.time()
        self.numIterations = 0

    def report(self, meanObjective, bestObjective, bestSolution):
        self.numIterations += 1
        return self.allowedTime - (time.time() - self.startTime)


# =====================================================================
# Your class with only the recombination switched
# =====================================================================
class RecombinationTest(ea.r0927848):
    def __init__(self, variant):
        # Same as r0927848.__init__, but with the silent reporter.
        self.distance_matrix = None
        self.reporter = SilentReporter()
        self.variant = variant

    def recombination(self, parents, objectives, c, alpha, beta):
        if self.variant == "current_ox":
            # Your recombination from r0927848.py, unchanged.
            return ea.r0927848.recombination(self, parents, objectives, c, alpha, beta)

        # Same pairing as your recombination: (0,1), (2,3), ...
        op = OPERATORS[self.variant]
        n_parents = parents.shape[0]
        if n_parents < 2:
            return np.empty((0, parents.shape[1]), dtype=np.int64)

        n_pairs = n_parents // 2
        children = []
        for child_idx in range(c):
            pair_idx = child_idx % n_pairs
            parent1 = parents[2 * pair_idx]
            parent2 = parents[2 * pair_idx + 1]
            children.append(op(parent1, parent2))

        return np.asarray(children, dtype=np.int64)


# =====================================================================
# Sanity check against the book examples (Figs. 4.14, 4.16, 4.17)
# =====================================================================
def check_operators():
    p1 = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
    p2 = np.array([9, 3, 7, 8, 2, 6, 5, 1, 4])

    # Force the book's cut points (positions 3..6, i.e. segment 4 5 6 7).
    real_choice = np.random.choice
    np.random.choice = lambda *a, **k: np.array([3, 6])
    try:
        assert list(pmx_crossover(p1, p2)) == [9, 3, 2, 4, 5, 6, 7, 1, 8], "PMX"
        assert list(order_crossover(p1, p2)) == [3, 8, 2, 4, 5, 6, 7, 1, 9], "OX"
    finally:
        np.random.choice = real_choice
    assert list(cycle_crossover(p1, p2)) == [1, 3, 7, 4, 2, 6, 5, 8, 9], "CX"

    # Every operator must return a valid permutation.
    base = np.arange(1, 50)
    for name, op in OPERATORS.items():
        for _ in range(300):
            a, b = np.random.permutation(base), np.random.permutation(base)
            assert sorted(op(a, b)) == list(base), name


# =====================================================================
# Benchmark
# =====================================================================
def run_variant(variant, seed, csv_path):
    np.random.seed(seed)
    solver = RecombinationTest(variant)
    t0 = time.time()
    best_route, best_distance = solver.optimize(
        csv_path
    )  # default parameters of optimize
    return {
        "best": float(best_distance),
        "gens": solver.reporter.numIterations,
        "time": time.time() - t0,
    }


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else CSV_PATH
    total = len(VARIANTS) * N_RUNS

    check_operators()
    print(
        "Operator check: PMX, OX and CX match the book examples; all operators give valid permutations."
    )

    print("=" * 84)
    print(f"Recombination benchmark on {csv_path}")
    print(
        f"{len(VARIANTS)} variants x {N_RUNS} runs, default parameters of r0927848.optimize"
    )
    print("=" * 84)

    # Warm up numba so compile time is not charged to the first variant.
    ea.population_distance(
        np.arange(1, 3, dtype=np.int64).reshape(1, 2), np.zeros((3, 3))
    )

    results = {v: [] for v in VARIANTS}
    done = 0
    t_start = time.time()
    for seed in range(N_RUNS):
        for v in VARIANTS:
            r = run_variant(v, seed, csv_path)
            results[v].append(r)
            done += 1
            print(
                f"[{done:2d}/{total}] run {seed + 1}  {v:<11s} best = {r['best']:12.2f}   "
                f"generations = {r['gens']:5d}   time = {r['time']:6.1f}s",
                flush=True,
            )

    # Average rank per run (1 = best variant on that run)
    ranks = {v: [] for v in VARIANTS}
    for s in range(N_RUNS):
        order = sorted(VARIANTS, key=lambda v: results[v][s]["best"])
        for rank, v in enumerate(order, start=1):
            ranks[v].append(rank)

    rows = []
    for v in VARIANTS:
        bests = np.array([r["best"] for r in results[v]])
        rows.append(
            (
                v,
                bests.mean(),
                bests.std(),
                bests.min(),
                bests.max(),
                np.mean(ranks[v]),
                np.mean([r["gens"] for r in results[v]]),
                np.mean([r["time"] for r in results[v]]),
            )
        )
    rows.sort(key=lambda row: row[1])

    header = (
        f"| {'#':>2} | {'recombination':<13} | {'mean best':>11} | {'std':>9} | {'min':>11} | "
        f"{'max':>11} | {'avg rank':>8} | {'gens':>6} | {'time/run':>8} |"
    )
    line = "+" + "-" * (len(header) - 2) + "+"

    print()
    print("RESULTS (tour length, lower is better; sorted by mean best)")
    print(line)
    print(header)
    print(line)
    for i, (v, mean, std, mn, mx, rk, gens, t) in enumerate(rows, start=1):
        print(
            f"| {i:>2} | {v:<13} | {mean:11.2f} | {std:9.2f} | {mn:11.2f} | "
            f"{mx:11.2f} | {rk:8.2f} | {gens:6.0f} | {t:7.1f}s |"
        )
    print(line)

    best = rows[0]
    print()
    print(
        f"BEST RECOMBINATION: {best[0]}  (mean {best[1]:.2f} ± {best[2]:.2f}, avg rank {best[5]:.2f})"
    )
    runner = rows[1]
    gap = runner[1] - best[1]
    noise = max(best[2], runner[2])
    verdict = (
        "clear win"
        if gap > noise
        else "within run-to-run noise, more runs needed to be sure"
    )
    print(f"Runner-up:          {runner[0]}  (gap {gap:.2f} -> {verdict})")
    print(f"Total time:         {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
