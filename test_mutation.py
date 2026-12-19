"""
Mutation benchmark for r0927848.

Runs YOUR algorithm (class r0927848 from r0927848.py, unchanged) and only
switches the mutation operator. Everything else (selection, OX recombination,
elimination, convergence check, optimize loop and its default parameters)
is inherited as-is.

Variants tested:
    old_inversion - your old inversion mutation (commented out in r0927848.py)
    mix           - your mixed mutation, operator chosen uniformly from 0..4
    swap          - only operator 0 of the mixed mutation
    insert        - only operator 1
    scramble      - only operator 2
    inversion     - only operator 3
    seg_insert    - only operator 4

For run i every variant uses seed i, so all variants start from the same
initial population.

The real Reporter is replaced by a silent one with the same 300 s time limit,
so r0927848.csv is not overwritten and no time is spent writing files.

Run:
    .venv/bin/python test_mutation.py              # tour50.csv
    .venv/bin/python test_mutation.py tour250.csv  # other instance
"""

import sys
import time

import numpy as np

import r0927848 as ea

CSV_PATH = "./tour50.csv"
N_RUNS = 3

VARIANTS = ["old_inversion", "mix", "swap", "insert", "scramble", "inversion", "seg_insert"]
FIXED_TYPE = {"swap": 0, "insert": 1, "scramble": 2, "inversion": 3, "seg_insert": 4}


# =====================================================================
# Silent reporter: same interface and time limit as Reporter.Reporter
# =====================================================================
class SilentReporter:
    def __init__(self, allowed_time=300):
        self.allowedTime = allowed_time
        self.startTime = time.time()
        self.numIterations = 0
        self.best_history = []

    def report(self, meanObjective, bestObjective, bestSolution):
        self.numIterations += 1
        self.best_history.append(bestObjective)
        return self.allowedTime - (time.time() - self.startTime)


# =====================================================================
# Your class with only the mutation switched
# =====================================================================
class MutationTest(ea.r0927848):
    def __init__(self, variant):
        # Same as r0927848.__init__, but with the silent reporter.
        self.distance_matrix = None
        self.reporter = SilentReporter()
        self.variant = variant

    def mutation(self, population, mp, m_max):
        if self.variant == "old_inversion":
            return self.old_inversion_mutation(population, mp, m_max)
        return self.mixed_mutation(population, mp, m_max)

    # ---- Your old inversion mutation (copied from the commented code) ----
    def old_inversion_mutation(self, population, mp, m_max):
        """
        Inversion mutation.

        Select two cut points and reverse
        the segment between them.
        """
        p = population.shape[0]

        for pIdx in range(p):
            if np.random.random() >= mp:
                continue

            chromosome = population[pIdx]
            cut1, cut2 = sorted(np.random.choice(chromosome.shape[0], 2, replace=False))
            chromosome[cut1 : cut2 + 1] = chromosome[cut1 : cut2 + 1][::-1]

        return population

    # ---- Your mixed mutation (copied); only the operator choice is switched ----
    # Mixed mutation implementation generated with Microsoft Copilot.
    def mixed_mutation(self, population, mp, m_max):
        """
        Mixed mutation with five operators:
        0: Swap
        1: Insert
        2: Scramble
        3: Inversion
        4: Segment insert

        Each individual has probability mp of being mutated.
        One mutation operator is selected uniformly at random.
        Every applied mutation is guaranteed to change the individual.

        m_max limits the segment length for scramble,
        inversion and segment insertion.
        """
        p, n = population.shape

        if n < 2:
            return population

        # (A) keep segment lengths valid even if m_max > n
        m_max = max(2, min(int(m_max), n))

        for idx in range(p):

            # Mutation probability per individual
            if np.random.random() >= mp:
                continue

            chromosome = population[idx]

            # TEST SWITCH: "mix" picks uniformly, other variants use one fixed operator
            if self.variant == "mix":
                mutation_type = np.random.randint(0, 5)
            else:
                mutation_type = FIXED_TYPE[self.variant]

            # 0. Swap mutation
            if mutation_type == 0:
                i, j = np.random.choice(n, 2, replace=False)
                chromosome[i], chromosome[j] = (chromosome[j], chromosome[i])

            # 1. Insert mutation
            elif mutation_type == 1:
                i, j = np.random.choice(n, 2, replace=False)
                # (B) j == i + 1 would put the city back where it already is
                while j == i + 1:
                    i, j = np.random.choice(n, 2, replace=False)

                city = chromosome[j]
                if j > i:
                    chromosome[i + 2 : j + 1] = chromosome[i + 1 : j].copy()
                    chromosome[i + 1] = city
                else:
                    chromosome[j:i] = chromosome[j + 1 : i + 1].copy()
                    chromosome[i] = city

            # 2. Scramble mutation
            elif mutation_type == 2:
                length = np.random.randint(2, m_max + 1)
                start = np.random.randint(0, n - length + 1)

                segment = chromosome[start : start + length].copy()
                shuffled = np.random.permutation(segment)
                # (C) a short shuffle often gives back the same order -> reshuffle
                while np.array_equal(shuffled, segment):
                    shuffled = np.random.permutation(segment)
                chromosome[start : start + length] = shuffled

            # 3. Inversion mutation
            elif mutation_type == 3:
                length = np.random.randint(2, m_max + 1)
                start = np.random.randint(0, n - length + 1)
                chromosome[start : start + length] = chromosome[start : start + length][
                    ::-1
                ]

            # 4. Segment insert mutation
            elif mutation_type == 4:
                length = np.random.randint(2, min(m_max, n - 1) + 1) if n > 2 else 1
                start = np.random.randint(0, n - length + 1)

                segment = chromosome[start : start + length].copy()
                remaining = np.concatenate(
                    (chromosome[:start], chromosome[start + length :])
                )

                # (D) never pick the original position `start`
                insert_pos = np.random.randint(0, len(remaining))
                if insert_pos >= start:
                    insert_pos += 1

                chromosome[:] = np.concatenate(
                    (remaining[:insert_pos], segment, remaining[insert_pos:])
                )

        return population


# =====================================================================
# Benchmark
# =====================================================================
def run_variant(variant, seed, csv_path):
    np.random.seed(seed)
    solver = MutationTest(variant)
    t0 = time.time()
    best_route, best_distance = solver.optimize(csv_path)  # default parameters of optimize
    return {
        "best": float(best_distance),
        "gens": solver.reporter.numIterations,
        "time": time.time() - t0,
        "hist": solver.reporter.best_history,
    }


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else CSV_PATH
    total = len(VARIANTS) * N_RUNS

    print("=" * 84)
    print(f"Mutation benchmark on {csv_path}")
    print(f"{len(VARIANTS)} variants x {N_RUNS} runs, default parameters of r0927848.optimize")
    print("=" * 84)

    # Warm up numba so compile time is not charged to the first variant.
    ea.population_distance(np.arange(1, 3, dtype=np.int64).reshape(1, 2), np.zeros((3, 3)))

    results = {v: [] for v in VARIANTS}
    done = 0
    t_start = time.time()
    for seed in range(N_RUNS):
        for v in VARIANTS:
            r = run_variant(v, seed, csv_path)
            results[v].append(r)
            done += 1
            print(
                f"[{done:2d}/{total}] run {seed + 1}  {v:<14s} best = {r['best']:12.2f}   "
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
        f"| {'#':>2} | {'mutation':<14} | {'mean best':>11} | {'std':>9} | {'min':>11} | "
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
            f"| {i:>2} | {v:<14} | {mean:11.2f} | {std:9.2f} | {mn:11.2f} | "
            f"{mx:11.2f} | {rk:8.2f} | {gens:6.0f} | {t:7.1f}s |"
        )
    print(line)

    best = rows[0]
    print()
    print(f"BEST MUTATION: {best[0]}  (mean {best[1]:.2f} ± {best[2]:.2f}, avg rank {best[5]:.2f})")
    runner = rows[1]
    gap = runner[1] - best[1]
    noise = max(best[2], runner[2])
    verdict = "clear win" if gap > noise else "within run-to-run noise, more runs needed to be sure"
    print(f"Runner-up:     {runner[0]}  (gap {gap:.2f} -> {verdict})")
    print(f"Total time:    {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
