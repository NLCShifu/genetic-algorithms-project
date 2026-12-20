"""
Elimination (survivor selection) benchmark for r0927848.

Runs YOUR algorithm (class r0927848 from r0927848.py, unchanged) and only
switches the elimination operator. Everything else (selection, recombination,
mutation, mutated parent copies, convergence check, optimize loop and its
default parameters) is inherited as-is.

Variants tested (book: Eiben & Smith, sections 5.3 and 5.5):
    current        - your current elimination in r0927848.py, called directly
                     (keep the best mu = (mu + lambda) / "replace worst")
    no_duplicates  - same, but with a "no duplicates" policy (book p. 89):
                     clones are only kept if there are not enough unique tours
    k_tournament   - k-tournament without replacement (k = 3) plus elitism
    round_robin    - round-robin tournament (book p. 89): every individual
                     meets q = 10 random opponents, the mu with most wins survive
    mu_comma_lambda- (mu, lambda) (book p. 89): parents are discarded, the best
                     mu of the offspring survive (children + mutated copies)
    fitness_sharing- fitness sharing (book p. 92-93) with the edge distance,
                     sigma_share = 0.2, alpha = 1, survivors chosen one by one
    crowding       - crowding (book p. 93): every survivor removes the most
                     similar of CF = 5 randomly chosen remaining individuals

Distance between two tours = edge distance: fraction of cities whose
successor differs (city 0 included), 0 = same tour, 1 = no shared edge.

For run i every variant uses seed i, so all variants start from the same
initial population.

The real Reporter is replaced by a silent one with the same 300 s time limit,
so r0927848.csv is not overwritten and no time is spent writing files.

Run:
    .venv/bin/python test_elimination.py              # tour50.csv
    .venv/bin/python test_elimination.py tour250.csv  # other instance
"""

import sys
import time

import numpy as np
from numba import jit

import r0927848 as ea

CSV_PATH = "./tour50.csv"
N_RUNS = 3

VARIANTS = [
    "current",
    "no_duplicates",
    "k_tournament",
    "round_robin",
    "mu_comma_lambda",
    "fitness_sharing",
    "crowding",
]

K_ELIM = 3  # tournament size for k_tournament
Q_ROUND_ROBIN = 10  # opponents per individual (book: q = 10)
SIGMA_SHARE = 0.2  # sharing radius (edge distance)
ALPHA_SHARE = 1.0  # shape of the sharing function (1 = linear)
CROWDING_FACTOR = 5  # CF: candidates checked per survivor


# =====================================================================
# Helpers
# =====================================================================
def successor_matrix(population):
    """(N, n-1) chromosomes -> (N, n) successor arrays, city 0 included."""
    N, L = population.shape
    tours = np.hstack((np.zeros((N, 1), dtype=np.int64), population))
    nxt = np.roll(tours, -1, axis=1)
    succ = np.empty((N, L + 1), dtype=np.int64)
    succ[np.arange(N)[:, None], tours] = nxt
    return succ


@jit(nopython=True)
def _seed_numba(seed):
    # numba has its own random generator; seed it too for reproducible runs.
    np.random.seed(seed)


@jit(nopython=True)
def _edge_distance(succ, i, j):
    n = succ.shape[1]
    d = 0
    for c in range(n):
        if succ[i, c] != succ[j, c]:
            d += 1
    return d / n


@jit(nopython=True)
def _random_alive(alive):
    # Rejection sampling: draw until an alive index is hit.
    N = alive.shape[0]
    while True:
        i = np.random.randint(0, N)
        if alive[i]:
            return i


@jit(nopython=True)
def _k_tournament(scores, mu, k):
    N = scores.shape[0]
    alive = np.ones(N, dtype=np.bool_)
    out = np.empty(mu, dtype=np.int64)

    best = np.argmax(scores)  # elitism
    out[0] = best
    alive[best] = False

    for t in range(1, mu):
        winner = _random_alive(alive)
        for _ in range(k - 1):
            c = _random_alive(alive)
            if scores[c] > scores[winner]:
                winner = c
        out[t] = winner
        alive[winner] = False
    return out


@jit(nopython=True)
def _fitness_sharing(succ, lengths, mu, sigma, alpha):
    """
    Survivors are chosen one by one. Each candidate's tour length is multiplied
    by 1 + sum of sh(d) over the survivors already chosen (sh(d(i,i)) = 1 is the
    "+1"), i.e. the book's F'(i) = F(i) / sum_j sh(d(i,j)) for minimisation.
    """
    N = succ.shape[0]
    penalty = np.ones(N)
    chosen = np.zeros(N, dtype=np.bool_)
    out = np.empty(mu, dtype=np.int64)

    for t in range(mu):
        best = -1
        best_val = np.inf
        for i in range(N):
            if not chosen[i]:
                v = lengths[i] * penalty[i]
                if best == -1 or v < best_val:
                    best = i
                    best_val = v
        out[t] = best
        chosen[best] = True

        for i in range(N):
            if not chosen[i]:
                d = _edge_distance(succ, i, best)
                if d <= sigma:
                    penalty[i] += 1.0 - (d / sigma) ** alpha
    return out


@jit(nopython=True)
def _crowding(succ, order, mu, cf):
    """
    Go through the individuals from best to worst. Each one that is still
    alive survives, and then removes the most similar of cf randomly chosen
    remaining individuals. Fill up with the best removed ones if needed.
    """
    N = succ.shape[0]
    alive = np.ones(N, dtype=np.bool_)
    out = np.empty(mu, dtype=np.int64)
    n_alive = N
    t = 0

    for idx in order:
        if t == mu:
            break
        if not alive[idx]:
            continue
        out[t] = idx
        t += 1
        alive[idx] = False
        n_alive -= 1

        if n_alive > 0 and t < mu:
            closest = -1
            closest_d = 2.0
            for _ in range(cf):
                c = _random_alive(alive)
                d = _edge_distance(succ, idx, c)
                if d < closest_d:
                    closest = c
                    closest_d = d
            alive[closest] = False
            n_alive -= 1

    # Not enough survivors (pool < 2 * mu): fill with the best of the rest.
    if t < mu:
        taken = np.zeros(N, dtype=np.bool_)
        for s in range(t):
            taken[out[s]] = True
        for idx in order:
            if t == mu:
                break
            if not taken[idx]:
                out[t] = idx
                taken[idx] = True
                t += 1
    return out


# =====================================================================
# Elimination variants
# Each gets the pool (population, children, mutants stacked) and returns
# (survivors, their scores) exactly like your elimination.
# =====================================================================
def elim_no_duplicates(pool, scores, mu):
    order = np.argsort(scores)[::-1]
    _, first = np.unique(pool[order], axis=0, return_index=True)
    is_first = np.zeros(order.shape[0], dtype=bool)
    is_first[first] = True
    # Unique tours first (best to worst), then the clones (best to worst).
    ranked = np.concatenate((order[is_first], order[~is_first]))
    return ranked[:mu]


def elim_k_tournament(pool, scores, mu):
    return _k_tournament(scores, mu, K_ELIM)


def elim_round_robin(pool, scores, mu):
    N = scores.shape[0]
    opponents = np.random.randint(0, N, size=(N, Q_ROUND_ROBIN))
    wins = np.sum(scores[:, None] > scores[opponents], axis=1)
    # Most wins first; ties broken at random.
    order = np.lexsort((np.random.rand(N), -wins))
    return order[:mu]


def elim_mu_comma_lambda(pool, scores, mu):
    # The pool is vstack((population, children, mutants)) -> the first mu rows
    # are the parents. Keep the best mu of the offspring only.
    offspring = np.arange(mu, scores.shape[0])
    if offspring.shape[0] < mu:
        offspring = np.arange(scores.shape[0])
    order = offspring[np.argsort(scores[offspring])[::-1]]
    return order[:mu]


def elim_fitness_sharing(pool, scores, mu):
    return _fitness_sharing(successor_matrix(pool), -scores, mu, SIGMA_SHARE, ALPHA_SHARE)


def elim_crowding(pool, scores, mu):
    order = np.argsort(scores)[::-1]
    return _crowding(successor_matrix(pool), order, mu, CROWDING_FACTOR)


ELIMINATIONS = {
    "no_duplicates": elim_no_duplicates,
    "k_tournament": elim_k_tournament,
    "round_robin": elim_round_robin,
    "mu_comma_lambda": elim_mu_comma_lambda,
    "fitness_sharing": elim_fitness_sharing,
    "crowding": elim_crowding,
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
# Your class with only the elimination switched
# =====================================================================
class EliminationTest(ea.r0927848):
    def __init__(self, variant):
        # Same as r0927848.__init__, but with the silent reporter.
        self.distance_matrix = None
        self.reporter = SilentReporter()
        self.variant = variant
        self.final_population = None

    def elimination(self, population, D, target_size):
        if self.variant == "current":
            # Your elimination from r0927848.py, unchanged.
            survivors, scores = ea.r0927848.elimination(self, population, D, target_size)
        else:
            scores = ea.population_distance(population, D)
            keep = ELIMINATIONS[self.variant](population, scores, target_size)
            survivors, scores = population[keep], scores[keep]
        self.final_population = survivors
        return survivors, scores


# =====================================================================
# Diversity of a population (for the table)
# =====================================================================
def diversity(population, n_pairs=500):
    succ = successor_matrix(population)
    N, n = succ.shape
    unique_frac = len(np.unique(population, axis=0)) / N
    i = np.random.randint(0, N, n_pairs)
    j = np.random.randint(0, N, n_pairs)
    edge_dist = np.mean(np.sum(succ[i] != succ[j], axis=1)) / n
    return unique_frac, edge_dist


# =====================================================================
# Sanity checks
# =====================================================================
def check_variants():
    np.random.seed(123)
    _seed_numba(123)
    L, N, mu = 30, 250, 100
    pool = np.array([np.random.permutation(np.arange(1, L + 1)) for _ in range(N)])
    pool[N // 2 :] = pool[: N // 2]  # half of the pool are clones
    D = np.random.rand(L + 1, L + 1) * 100
    scores = ea.population_distance(pool, D)

    for name, fn in ELIMINATIONS.items():
        keep = np.asarray(fn(pool, scores, mu))
        assert keep.shape[0] == mu, name
        assert len(set(keep.tolist())) == mu, f"{name}: picks an index twice"
        if name != "mu_comma_lambda":
            assert np.argmax(scores) in keep or scores[keep].max() == scores.max(), (
                f"{name}: best individual lost"
            )

    keep = elim_no_duplicates(pool, scores, mu)
    assert len(np.unique(pool[keep], axis=0)) == mu, "no_duplicates keeps clones"
    keep = elim_mu_comma_lambda(pool, scores, mu)
    assert keep.min() >= mu, "mu_comma_lambda keeps a parent"


# =====================================================================
# Benchmark
# =====================================================================
def run_variant(variant, seed, csv_path):
    np.random.seed(seed)
    _seed_numba(seed)
    solver = EliminationTest(variant)
    t0 = time.time()
    best_route, best_distance = solver.optimize(csv_path)  # default parameters of optimize
    unique_frac, edge_dist = diversity(solver.final_population)
    return {
        "best": float(best_distance),
        "gens": solver.reporter.numIterations,
        "time": time.time() - t0,
        "unique": unique_frac,
        "edge": edge_dist,
    }


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else CSV_PATH
    total = len(VARIANTS) * N_RUNS

    check_variants()
    print("Variant check: right number of survivors, no index twice, best kept "
          "(except (mu, lambda)), no clones with no_duplicates.")

    print("=" * 96)
    print(f"Elimination benchmark on {csv_path}")
    print(f"{len(VARIANTS)} variants x {N_RUNS} runs, default parameters of r0927848.optimize")
    print("=" * 96)

    results = {v: [] for v in VARIANTS}
    done = 0
    t_start = time.time()
    for seed in range(N_RUNS):
        for v in VARIANTS:
            r = run_variant(v, seed, csv_path)
            results[v].append(r)
            done += 1
            print(
                f"[{done:2d}/{total}] run {seed + 1}  {v:<15s} best = {r['best']:12.2f}   "
                f"generations = {r['gens']:5d}   time = {r['time']:6.1f}s   "
                f"unique = {r['unique']:.2f}",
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
                np.mean([r["unique"] for r in results[v]]),
                np.mean([r["edge"] for r in results[v]]),
            )
        )
    rows.sort(key=lambda row: row[1])

    header = (
        f"| {'#':>2} | {'elimination':<15} | {'mean best':>11} | {'std':>9} | {'min':>11} | "
        f"{'max':>11} | {'avg rank':>8} | {'gens':>6} | {'time/run':>8} | {'unique':>6} | {'edge':>5} |"
    )
    line = "+" + "-" * (len(header) - 2) + "+"

    print()
    print("RESULTS (tour length, lower is better; sorted by mean best)")
    print(line)
    print(header)
    print(line)
    for i, (v, mean, std, mn, mx, rk, gens, t, uq, ed) in enumerate(rows, start=1):
        print(
            f"| {i:>2} | {v:<15} | {mean:11.2f} | {std:9.2f} | {mn:11.2f} | "
            f"{mx:11.2f} | {rk:8.2f} | {gens:6.0f} | {t:7.1f}s | {uq:6.2f} | {ed:5.2f} |"
        )
    print(line)
    print("unique = fraction of distinct tours in the final population (1 = all different)")
    print("edge   = mean edge distance between random pairs in the final population "
          "(0 = identical, 1 = no shared edge)")

    best = rows[0]
    print()
    print(f"BEST ELIMINATION: {best[0]}  (mean {best[1]:.2f} ± {best[2]:.2f}, avg rank {best[5]:.2f})")
    runner = rows[1]
    gap = runner[1] - best[1]
    noise = max(best[2], runner[2])
    verdict = "clear win" if gap > noise else "within run-to-run noise, more runs needed to be sure"
    print(f"Runner-up:        {runner[0]}  (gap {gap:.2f} -> {verdict})")
    print(f"Total time:       {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
