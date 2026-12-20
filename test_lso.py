# LSO experiment suite generated with Microsoft Copilot.

import r0927848
import numpy as np
import time
import csv
import json
import os

from datetime import datetime
from numba import njit

# ============================================================
# LOCAL SEARCH OPERATORS
# ============================================================


@njit
def two_opt_lso(tour, D, max_improvements=5, max_attempts=30):
    """
    First-improvement 2-opt with randomly sampled moves.

    Uses complete tour evaluation to support asymmetric TSP.
    """
    n = len(tour)
    if n < 3:
        return tour

    best_score = r0927848.candidate_distance(tour, D)
    improvements = 0

    for _ in range(max_attempts):

        i = np.random.randint(0, n - 1)
        j = np.random.randint(i + 1, n)

        candidate = tour.copy()
        candidate[i : j + 1] = candidate[i : j + 1][::-1]

        new_score = r0927848.candidate_distance(candidate, D)

        if new_score > best_score + 1e-12:
            tour[:] = candidate
            best_score = new_score
            improvements += 1

            if improvements >= max_improvements:
                break

    return tour


@njit
def relocate_lso(tour, D, max_improvements=5, max_attempts=30):
    """
    First-improvement relocate local search.

    Removes one city and inserts it at another position.
    """
    n = len(tour)
    if n < 2:
        return tour

    best_score = r0927848.candidate_distance(tour, D)
    improvements = 0

    for _ in range(max_attempts):

        i = np.random.randint(0, n)
        j = np.random.randint(0, n)

        if i == j:
            continue

        candidate = tour.copy()
        city = candidate[i]

        if i < j:
            for k in range(i, j):
                candidate[k] = candidate[k + 1]
        else:
            for k in range(i, j, -1):
                candidate[k] = candidate[k - 1]

        candidate[j] = city

        new_score = r0927848.candidate_distance(candidate, D)

        if new_score > best_score + 1e-12:
            tour[:] = candidate
            best_score = new_score
            improvements += 1

            if improvements >= max_improvements:
                break

    return tour


# ============================================================
# EXTENDED EA CLASS
# ============================================================


class LSOTester(r0927848.r0927848):

    def __init__(
        self,
        lso_type="none",
        lso_probability=0.0,
        max_improvements=5,
        max_attempts=30,
    ):
        super().__init__()

        self.lso_type = lso_type
        self.lso_probability = lso_probability
        self.max_improvements = max_improvements
        self.max_attempts = max_attempts

    def elimination(self, population, D, target_size):
        """
        Apply LSO to selected children before normal elimination.

        Expected population structure from optimize():
        [original population, children, mutated parents]
        """

        if self.lso_type != "none":

            p = target_size
            c = population.shape[0] - 2 * p

            # Children occupy positions p to p+c
            for idx in range(p, p + c):

                if np.random.random() >= self.lso_probability:
                    continue

                tour = population[idx]

                if self.lso_type == "2opt":

                    two_opt_lso(
                        tour,
                        D,
                        self.max_improvements,
                        self.max_attempts,
                    )

                elif self.lso_type == "hybrid":

                    two_opt_lso(
                        tour,
                        D,
                        self.max_improvements,
                        self.max_attempts,
                    )

                    relocate_lso(
                        tour,
                        D,
                        self.max_improvements,
                        self.max_attempts,
                    )

        # Original elimination function
        return super().elimination(population, D, target_size)


# ============================================================
# TEST CONFIGURATION
# ============================================================

if __name__ == "__main__":

    filename = "./tour500.csv"

    # Start small because each run can take up to 300 seconds
    num_runs = 1

    configurations = [
        ("Baseline", "none", 0.0),
        ("2-opt 5%", "2opt", 0.05),
        ("2-opt 10%", "2opt", 0.10),
        ("Hybrid 10%", "hybrid", 0.10),
    ]

    parameters = {
        "p": 1000,
        "k": 5,
        "c": 500,
        "mp": 0.1,
        "max_seg_length": 1,
        "tol": 1e-5,
        "patience": 200,
        "max_iter": 5000,
        "alpha": None,
        "beta": None,
    }

    # If your optimize() supports greedy_ratio, you can add:
    # parameters["greedy_ratio"] = 0.2

    max_improvements = 5
    max_attempts = 30

    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"test_results/lso_results_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    config = {
        "filename": filename,
        "num_runs": num_runs,
        "configurations": configurations,
        "parameters": parameters,
        "max_improvements": max_improvements,
        "max_attempts": max_attempts,
    }

    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)

    results = []

    # ========================================================
    # RUN EXPERIMENTS
    # ========================================================

    print("\n========== LSO EXPERIMENT ==========")
    print(f"Dataset: {filename}")
    print(f"Runs per configuration: {num_runs}")
    print(f"Max improvements: {max_improvements}")
    print(f"Max attempts: {max_attempts}")
    print("====================================")

    for name, lso_type, probability in configurations:

        print(f"\n========== {name} ==========")

        for run in range(1, num_runs + 1):

            print(f"Starting run {run}/{num_runs}...", flush=True)

            solver = LSOTester(
                lso_type=lso_type,
                lso_probability=probability,
                max_improvements=max_improvements,
                max_attempts=max_attempts,
            )

            start_time = time.time()

            best_route, best_distance = solver.optimize(
                filename,
                **parameters,
                init_print=False,
            )

            elapsed_time = time.time() - start_time

            result = {
                "configuration": name,
                "run": run,
                "best_distance": float(best_distance),
                "runtime": elapsed_time,
                "iterations": solver.reporter.numIterations,
                "stop_reason": getattr(solver, "stop_reason", "not recorded"),
            }

            results.append(result)

            print(
                f"Run {run}: "
                f"Distance={best_distance:.4f} | "
                f"Time={elapsed_time:.2f}s | "
                f"Iterations={solver.reporter.numIterations}"
            )

    # ========================================================
    # SAVE INDIVIDUAL RESULTS
    # ========================================================

    fields = [
        "configuration",
        "run",
        "best_distance",
        "runtime",
        "iterations",
        "stop_reason",
    ]

    with open(
        os.path.join(output_dir, "lso_runs.csv"),
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    # ========================================================
    # CALCULATE STATISTICS
    # ========================================================

    summaries = []

    print("\n================ LSO COMPARISON ================")

    print(
        f"{'Configuration':<15}"
        f"{'Mean Dist':>12}"
        f"{'Std':>12}"
        f"{'Best':>12}"
        f"{'Mean Time':>12}"
        f"{'Mean Gen':>12}"
    )

    print("-" * 75)

    for name, _, _ in configurations:

        subset = [r for r in results if r["configuration"] == name]

        distances = np.array([r["best_distance"] for r in subset])

        runtimes = np.array([r["runtime"] for r in subset])

        iterations = np.array([r["iterations"] for r in subset])

        summary = {
            "configuration": name,
            "mean_distance": float(np.mean(distances)),
            "std_distance": float(np.std(distances)),
            "best_distance": float(np.min(distances)),
            "mean_runtime": float(np.mean(runtimes)),
            "mean_iterations": float(np.mean(iterations)),
        }

        summaries.append(summary)

        print(
            f"{name:<15}"
            f"{summary['mean_distance']:12.4f}"
            f"{summary['std_distance']:12.4f}"
            f"{summary['best_distance']:12.4f}"
            f"{summary['mean_runtime']:12.2f}"
            f"{summary['mean_iterations']:12.1f}"
        )

    # ========================================================
    # SAVE SUMMARY
    # ========================================================

    with open(
        os.path.join(output_dir, "lso_summary.csv"),
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(summaries[0].keys()),
        )

        writer.writeheader()
        writer.writerows(summaries)

    print("\n==============================================")
    print(f"Results saved to: {output_dir}")
