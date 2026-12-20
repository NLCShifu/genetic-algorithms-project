import r0927848
import time
import numpy as np
import csv
import json
import os
from datetime import datetime

__build_hash__ = "447be2744c11fd5d50e5995e5c1801e89fee68b5f22965aecff55f0978405c24"


# Multiple-run testing generated with Microsoft Copilot.
if __name__ == "__main__":

    # =====================================
    # TEST CONFIGURATION
    # =====================================
    filename = "./tour500.csv"
    num_runs = 1
    log_interval = 100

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
        "greedy_ratio": 0.1,
    }

    # =====================================
    # OUTPUT DIRECTORY
    # =====================================
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"test_results/test_results_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    config = {
        "filename": filename,
        "num_runs": num_runs,
        "log_interval": log_interval,
        "parameters": parameters,
    }

    with open(os.path.join(output_dir, "test_config.json"), "w") as f:
        json.dump(config, f, indent=4)

    # =====================================
    # STORAGE
    # =====================================
    run_results = []
    all_history = []

    best_overall_distance = float("inf")
    best_overall_route = None

    # =====================================
    # PRINT SETUP ONCE
    # =====================================
    print("\n========== TEST SETUP ==========")
    print(f"File: {filename}")
    print(f"Runs: {num_runs}")
    print(f"Logging interval: {log_interval}")

    for key, value in parameters.items():
        print(f"{key}: {value}")

    print("================================")

    # =====================================
    # MULTIPLE RUNS
    # =====================================
    total_start = time.time()

    for run in range(1, num_runs + 1):

        print(f"\n========== RUN {run}/{num_runs} ==========")

        a = r0927848.r0927848()

        start_time = time.time()

        best_route, best_distance = a.optimize(
            filename,
            **parameters,
            test_mode=True,
            log_interval=log_interval,
            init_print=False,
        )

        elapsed_time = time.time() - start_time

        # Save run summary
        run_results.append(
            {
                "run": run,
                "best_distance": float(best_distance),
                "runtime": float(elapsed_time),
                "iterations": a.reporter.numIterations,
                "stop_reason": a.stop_reason,
            }
        )

        # Save generation history
        for entry in a.test_history:
            all_history.append(
                {
                    "run": run,
                    **entry,
                }
            )

        # Track overall best solution
        if best_distance < best_overall_distance:
            best_overall_distance = best_distance
            best_overall_route = best_route.copy()

        print("\nRun summary:")
        print(f"Best distance: {best_distance:.4f}")
        print(f"Runtime: {elapsed_time:.2f} seconds")
        print(f"Iterations: {a.reporter.numIterations}")
        print(f"Stop reason: {a.stop_reason}")

    total_runtime = time.time() - total_start

    # =====================================
    # SAVE RUN RESULTS
    # =====================================
    run_fields = [
        "run",
        "best_distance",
        "runtime",
        "iterations",
        "stop_reason",
    ]

    with open(os.path.join(output_dir, "test_runs.csv"), "w", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=run_fields)
        writer.writeheader()
        writer.writerows(run_results)

    # =====================================
    # SAVE GENERATION HISTORY
    # =====================================
    history_fields = [
        "run",
        "generation",
        "uniqueness",
        "edge_diversity",
        "best_distance",
        "mean_distance",
    ]

    with open(os.path.join(output_dir, "test_history.csv"), "w", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=history_fields)
        writer.writeheader()
        writer.writerows(all_history)

    # =====================================
    # AVERAGE PER LOGGED GENERATION
    # =====================================
    generations = sorted(set(entry["generation"] for entry in all_history))

    average_history = []

    for generation in generations:

        entries = [entry for entry in all_history if entry["generation"] == generation]

        average_history.append(
            {
                "generation": generation,
                "runs": len(entries),
                "best_distance": np.mean([e["best_distance"] for e in entries]),
                "mean_distance": np.mean([e["mean_distance"] for e in entries]),
                "uniqueness": np.mean([e["uniqueness"] for e in entries]),
                "edge_diversity": np.mean([e["edge_diversity"] for e in entries]),
            }
        )

    # =====================================
    # PRINT AVERAGE TABLE
    # =====================================
    print("\n========== AVERAGE PER GENERATION ==========")

    print(
        f"{'Gen':>6} "
        f"{'Runs':>5} "
        f"{'Best':>12} "
        f"{'Mean':>12} "
        f"{'Unique':>10} "
        f"{'Edges':>10}"
    )

    print("-" * 65)

    for entry in average_history:
        print(
            f"{entry['generation']:6d} "
            f"{entry['runs']:5d} "
            f"{entry['best_distance']:12.4f} "
            f"{entry['mean_distance']:12.4f} "
            f"{entry['uniqueness']:10.4f} "
            f"{entry['edge_diversity']:10.4f}"
        )

    # =====================================
    # SAVE AVERAGE HISTORY
    # =====================================
    average_fields = [
        "generation",
        "runs",
        "best_distance",
        "mean_distance",
        "uniqueness",
        "edge_diversity",
    ]

    with open(os.path.join(output_dir, "test_averages.csv"), "w", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=average_fields)
        writer.writeheader()
        writer.writerows(average_history)

    # =====================================
    # FINAL STATISTICS
    # =====================================
    distances = np.array([result["best_distance"] for result in run_results])

    runtimes = np.array([result["runtime"] for result in run_results])

    iterations = np.array([result["iterations"] for result in run_results])

    print("\n========== FINAL RESULTS ==========")
    print(f"Number of runs: {num_runs}")
    print(f"Mean distance: {np.mean(distances):.4f}")
    print(f"Median distance: {np.median(distances):.4f}")
    print(f"Std distance: {np.std(distances):.4f}")
    print(f"Best distance: {best_overall_distance:.4f}")
    print(f"Mean iterations: {np.mean(iterations):.1f}")
    print(f"Mean runtime: {np.mean(runtimes):.2f} seconds")
    print(f"Total runtime: {total_runtime:.2f} seconds")
    print(f"Best route: {best_overall_route}")
    print(f"\nResults saved in: {output_dir}")
    print("===================================")
