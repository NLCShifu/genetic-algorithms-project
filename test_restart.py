"""
Restart benchmark for r0927848.

Compares YOUR current algorithm with the same algorithm plus a restart:
when the edge diversity of the population drops below a threshold, keep the
best (unique) tours and refill the rest of the population with heavily
mutated copies of them.

Your class r0927848 is used unchanged. The restart is added by wrapping your
elimination: after your elimination has chosen the survivors, the diversity
is checked (with your population_diversity) and, if too low, the survivors
are replaced by the restarted population. The heavy mutation is your own
mutation function applied several times.

Variants:
    current            - your algorithm with its default parameters
                         (stops by the convergence check)
    restart_*          - restart variants (see RESTART_CONFIGS), without
                         convergence stop, running until the time limit

For run i every variant uses seed i, so all variants start from the same
initial population.

The real Reporter is replaced by a silent one with the same time limit,
so r0927848.csv is not overwritten and no time is spent writing files.

Run:
    .venv/bin/python test_restart.py              # tour50.csv
    .venv/bin/python test_restart.py tour250.csv  # other instance
    .venv/bin/python test_restart.py tour250.csv 3  # other instance, 3 runs
"""

import sys
import time

import numpy as np

import r0927848 as ea

CSV_PATH = "./tour500.csv"
N_RUNS = 1
TIME_LIMIT = 300  # seconds per run (assignment limit); lower it for quick tests

CHECK_EVERY = 100  # check the diversity every N generations

# name -> (edge diversity threshold, fraction of population kept, mutation passes)
RESTART_CONFIGS = {
    "restart_t05_k10": (0.05, 0.10, 3),
    "restart_t05_k01": (0.05, 0.01, 3),
    "restart_t10_k10": (0.10, 0.10, 3),
}

NO_STOP = dict(
    patience=10**9, max_iter=10**9
)  # disables the convergence/iteration stop

VARIANTS = ["current"] + list(RESTART_CONFIGS)


# =====================================================================
# Silent reporter: same interface as Reporter.Reporter, also tracks when
# the best tour was found
# =====================================================================
class SilentReporter:
    def __init__(self, allowed_time=TIME_LIMIT):
        self.allowedTime = allowed_time
        self.startTime = time.time()
        self.numIterations = 0
        self.best = np.inf
        self.time_of_best = 0.0
        self.gen_of_best = 0

    def report(self, meanObjective, bestObjective, bestSolution):
        self.numIterations += 1
        elapsed = time.time() - self.startTime
        if bestObjective < self.best:
            self.best = bestObjective
            self.time_of_best = elapsed
            self.gen_of_best = self.numIterations
        return self.allowedTime - elapsed


# =====================================================================
# Your class with an optional restart around your elimination
# =====================================================================
class RestartTest(ea.r0927848):
    def __init__(self, variant):
        # Same as r0927848.__init__, but with the silent reporter.
        self.distance_matrix = None
        self.reporter = SilentReporter()
        self.variant = variant
        self.restart_config = RESTART_CONFIGS.get(variant)
        self.generation = 0
        self.n_restarts = 0

    def elimination(self, population, D, target_size):
        # Your elimination from r0927848.py, unchanged.
        survivors, scores = ea.r0927848.elimination(self, population, D, target_size)

        self.generation += 1
        if self.restart_config is None or self.generation % CHECK_EVERY != 0:
            return survivors, scores

        threshold, keep_frac, passes = self.restart_config
        _, edge_diversity = self.population_diversity(survivors)  # your function
        if edge_diversity < threshold:
            survivors, scores = self.restart(survivors, scores, D, keep_frac, passes)
        return survivors, scores

    def restart(self, population, scores, D, keep_frac, passes):
        """
        Keep the best unique tours, refill the rest of the population with
        copies of them mutated `passes` times with your mutation (mp = 1.0).
        """
        p, L = population.shape
        n_keep = max(1, int(keep_frac * p))

        # Best unique tours (a converged population is mostly clones).
        order = np.argsort(scores)[::-1]
        _, first = np.unique(population[order], axis=0, return_index=True)
        unique_order = order[np.sort(first)]  # unique tours, best first
        elites = population[unique_order[:n_keep]]

        # New individuals: random elites, heavily mutated.
        n_new = p - elites.shape[0]
        new = elites[np.random.randint(0, elites.shape[0], n_new)].copy()
        m_max = L  # full-length segments, as in optimize with max_seg_length = 1
        for _ in range(passes):
            new = self.mutation(new, 1.0, m_max)  # your mutation

        restarted = np.vstack((elites, new))
        self.n_restarts += 1
        return restarted, ea.population_distance(restarted, D)


# =====================================================================
# Benchmark
# =====================================================================
def run_variant(variant, seed, csv_path):
    np.random.seed(seed)
    solver = RestartTest(variant)
    kwargs = {} if variant == "current" else NO_STOP
    t0 = time.time()
    best_route, best_distance = solver.optimize(csv_path, **kwargs)
    return {
        "best": float(best_distance),
        "gens": solver.reporter.numIterations,
        "time": time.time() - t0,
        "time_of_best": solver.reporter.time_of_best,
        "restarts": solver.n_restarts,
    }


def main():
    global N_RUNS
    csv_path = sys.argv[1] if len(sys.argv) > 1 else CSV_PATH
    if len(sys.argv) > 2:
        N_RUNS = int(sys.argv[2])  # e.g. python test_restart.py tour250.csv 3
    total = len(VARIANTS) * N_RUNS

    print("=" * 100)
    print(f"Restart benchmark on {csv_path}")
    print(
        f"{len(VARIANTS)} variants x {N_RUNS} runs, time limit {TIME_LIMIT}s, "
        f"diversity checked every {CHECK_EVERY} generations"
    )
    for name, (thr, keep, passes) in RESTART_CONFIGS.items():
        print(
            f"  {name:<17s}: restart when edge diversity < {thr}, keep best {keep:.0%} "
            f"unique tours, refill with {passes}x mutated copies"
        )
    print("=" * 100)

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
                f"[{done:2d}/{total}] run {seed + 1}  {v:<17s} best = {r['best']:12.2f}   "
                f"best found at {r['time_of_best']:6.1f}s   gens = {r['gens']:6d}   "
                f"restarts = {r['restarts']:3d}   time = {r['time']:6.1f}s",
                flush=True,
            )

    # Average rank per run (1 = best variant on that run, ties share their rank)
    ranks = {v: [] for v in VARIANTS}
    for s in range(N_RUNS):
        values = {v: results[v][s]["best"] for v in VARIANTS}
        for v in VARIANTS:
            better = sum(1 for w in VARIANTS if values[w] < values[v] - 1e-9)
            equal = sum(1 for w in VARIANTS if abs(values[w] - values[v]) <= 1e-9)
            ranks[v].append(better + (equal + 1) / 2)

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
                np.mean([r["restarts"] for r in results[v]]),
                np.mean([r["time_of_best"] for r in results[v]]),
                np.mean([r["time"] for r in results[v]]),
            )
        )
    rows.sort(key=lambda row: row[1])

    header = (
        f"| {'#':>2} | {'setup':<17} | {'mean best':>11} | {'std':>9} | {'min':>11} | "
        f"{'max':>11} | {'avg rank':>8} | {'gens':>7} | {'restarts':>8} | "
        f"{'best at':>8} | {'time/run':>8} |"
    )
    line = "+" + "-" * (len(header) - 2) + "+"

    print()
    print("RESULTS (tour length, lower is better; sorted by mean best)")
    print(line)
    print(header)
    print(line)
    for i, (v, mean, std, mn, mx, rk, gens, rs, tb, t) in enumerate(rows, start=1):
        print(
            f"| {i:>2} | {v:<17} | {mean:11.2f} | {std:9.2f} | {mn:11.2f} | "
            f"{mx:11.2f} | {rk:8.2f} | {gens:7.0f} | {rs:8.1f} | {tb:7.1f}s | {t:7.1f}s |"
        )
    print(line)
    print(
        "best at = time at which the final best tour was found (late = still improving)"
    )

    best = rows[0]
    print()
    print(
        f"BEST SETUP: {best[0]}  (mean {best[1]:.2f} ± {best[2]:.2f}, avg rank {best[5]:.2f})"
    )
    runner = rows[1]
    gap = runner[1] - best[1]
    noise = max(best[2], runner[2])
    verdict = (
        "clear win"
        if gap > noise
        else "within run-to-run noise, more runs needed to be sure"
    )
    print(f"Runner-up:  {runner[0]}  (gap {gap:.2f} -> {verdict})")
    current = next(r for r in rows if r[0] == "current")
    print(
        f"vs current: {best[0]} is {100 * (current[1] - best[1]) / current[1]:.2f}% shorter on average"
    )
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
