import r0927848
import sys
import time
import numpy as np
import csv
import json
import os
from datetime import datetime
from numba import jit

__build_hash__ = "447be2744c11fd5d50e5995e5c1801e89fee68b5f22965aecff55f0978405c24"


@jit(nopython=True)
def seed_numba(seed):
    # numba code (e.g. the relocate LSO) has its own random generator
    np.random.seed(seed)


# Multiple-run testing generated with Microsoft Copilot.
if __name__ == "__main__":

    # =====================================
    # TEST CONFIGURATION
    # =====================================
    # Usage: python test.py [file] [runs]   e.g. python test.py tour250.csv 3
    filename = sys.argv[1] if len(sys.argv) > 1 else "./tour500.csv"
    num_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    log_interval = 10

    # Parameters shared by every setup
    parameters = {
        "p": 600,
        "k": 5,
        "c": 0.25,
        "mp": 0.1,
        "max_seg_length": 1,
        "tol": 1e-5,
        "patience": 10**9,
        "max_iter": 10**9,
        "alpha": None,
        "beta": None,
        "greedy_ratio": 0.1,
        "lso_probability": 1,
        "candidate_k": 20,
        "q": 10,
        "restart_interval": 100,
        "restart_threshold": 0.1,
        "restart_keep_ratio": 0.01,
        "restart_mutation_passes": 5,
    }

    # Setups to compare: only what differs from `parameters`.
    # Restart setups get a huge max_iter so they really use the whole time limit
    # (with restart on, the convergence check is off, but max_iter still applies).
    setups = {
        # "baseline": {"elimination_method": "best", "restart": False},
        "round_robin": {"elimination_method": "round_robin", "restart": False},
        # "restart": {"elimination_method": "best", "restart": True, "max_iter": 10**9},
        # "round_robin + restart": {
        #     "elimination_method": "round_robin",
        #     "restart": True,
        #     "max_iter": 10**9,
        # },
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
        "setups": setups,
    }

    with open(os.path.join(output_dir, "test_config.json"), "w") as f:
        json.dump(config, f, indent=4)

    # =====================================
    # PRINT SETUP ONCE
    # =====================================
    print("\n========== TEST SETUP ==========")
    print(f"File: {filename}")
    print(f"Runs per setup: {num_runs}")
    print(f"Logging interval: {log_interval}")

    for key, value in parameters.items():
        print(f"{key}: {value}")

    print("\nSetups:")
    for name, overrides in setups.items():
        print(f"  {name:<22} {overrides}")

    print("================================")

    # =====================================
    # STORAGE
    # =====================================
    run_results = []
    all_history = []

    # =====================================
    # MULTIPLE RUNS PER SETUP
    # Run i uses seed i in every setup -> same initial population
    # =====================================
    total_start = time.time()

    for name, overrides in setups.items():
        for run in range(1, num_runs + 1):

            print(f"\n========== {name.upper()} | RUN {run}/{num_runs} ==========")

            np.random.seed(run)
            seed_numba(run)

            a = r0927848.r0927848()

            start_time = time.time()

            best_route, best_distance = a.optimize(
                filename,
                **{**parameters, **overrides},
                test_mode=True,
                log_interval=log_interval,
                init_print=False,
            )

            elapsed_time = time.time() - start_time

            # Save run summary
            run_results.append(
                {
                    "setup": name,
                    "run": run,
                    "best_distance": float(best_distance),
                    "runtime": float(elapsed_time),
                    "iterations": a.reporter.numIterations,
                    "restarts": a.restart_count,
                    "stop_reason": a.stop_reason,
                    "final_uniqueness": a.test_history[-1]["uniqueness"],
                    "final_edge_diversity": a.test_history[-1]["edge_diversity"],
                    "best_route": " ".join(str(c) for c in best_route),
                }
            )

            # Save generation history
            for entry in a.test_history:
                all_history.append({"setup": name, "run": run, **entry})

            print("\nRun summary:")
            print(f"Best distance: {best_distance:.4f}")
            print(f"Runtime: {elapsed_time:.2f} seconds")
            print(f"Iterations: {a.reporter.numIterations}")
            print(f"Restarts: {a.restart_count}")
            print(f"Stop reason: {a.stop_reason}")

    total_runtime = time.time() - total_start

    # =====================================
    # SAVE RUN RESULTS AND HISTORY
    # =====================================
    with open(os.path.join(output_dir, "test_runs.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(run_results[0].keys()))
        writer.writeheader()
        writer.writerows(run_results)

    history_fields = [
        "setup",
        "run",
        "generation",
        "time",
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
    # AVERAGE PER LOGGED GENERATION (per setup)
    # =====================================
    average_history = []

    for name in setups:
        setup_history = [e for e in all_history if e["setup"] == name]
        generations = sorted(set(e["generation"] for e in setup_history))

        print(f"\n========== AVERAGE PER GENERATION: {name} ==========")
        print(
            f"{'Gen':>6} {'Runs':>5} {'Time':>8} {'Best':>12} {'Mean':>12} "
            f"{'Unique':>10} {'Edges':>10}"
        )
        print("-" * 74)

        for generation in generations:
            entries = [e for e in setup_history if e["generation"] == generation]
            row = {
                "setup": name,
                "generation": generation,
                "runs": len(entries),
                "time": np.mean([e["time"] for e in entries]),
                "best_distance": np.mean([e["best_distance"] for e in entries]),
                "mean_distance": np.mean([e["mean_distance"] for e in entries]),
                "uniqueness": np.mean([e["uniqueness"] for e in entries]),
                "edge_diversity": np.mean([e["edge_diversity"] for e in entries]),
            }
            average_history.append(row)
            print(
                f"{row['generation']:6d} {row['runs']:5d} {row['time']:7.1f}s "
                f"{row['best_distance']:12.4f} {row['mean_distance']:12.4f} "
                f"{row['uniqueness']:10.4f} {row['edge_diversity']:10.4f}"
            )

    with open(os.path.join(output_dir, "test_averages.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(average_history[0].keys()))
        writer.writeheader()
        writer.writerows(average_history)

    # =====================================
    # COMPARISON TABLE
    # =====================================
    rows = []
    for name in setups:
        results = [r for r in run_results if r["setup"] == name]
        distances = np.array([r["best_distance"] for r in results])
        rows.append(
            {
                "setup": name,
                "mean": distances.mean(),
                "std": distances.std(),
                "best": distances.min(),
                "worst": distances.max(),
                "iterations": np.mean([r["iterations"] for r in results]),
                "restarts": np.mean([r["restarts"] for r in results]),
                "runtime": np.mean([r["runtime"] for r in results]),
                "unique": np.mean([r["final_uniqueness"] for r in results]),
                "edges": np.mean([r["final_edge_diversity"] for r in results]),
            }
        )
    rows.sort(key=lambda r: r["mean"])

    header = (
        f"| {'#':>2} | {'setup':<22} | {'mean':>12} | {'std':>9} | {'best':>12} | "
        f"{'worst':>12} | {'gens':>7} | {'restarts':>8} | {'time':>8} | "
        f"{'unique':>6} | {'edges':>5} |"
    )
    line = "+" + "-" * (len(header) - 2) + "+"

    print(
        f"\n========== COMPARISON ({filename}, {num_runs} run(s) per setup) =========="
    )
    print("tour length, lower is better; sorted by mean")
    print(line)
    print(header)
    print(line)
    for i, r in enumerate(rows, start=1):
        print(
            f"| {i:>2} | {r['setup']:<22} | {r['mean']:12.2f} | {r['std']:9.2f} | "
            f"{r['best']:12.2f} | {r['worst']:12.2f} | {r['iterations']:7.0f} | "
            f"{r['restarts']:8.1f} | {r['runtime']:7.1f}s | {r['unique']:6.2f} | "
            f"{r['edges']:5.2f} |"
        )
    print(line)
    print("unique / edges = diversity of the final population")

    winner = rows[0]
    print(
        f"\nBEST SETUP: {winner['setup']}  (mean {winner['mean']:.4f} ± {winner['std']:.4f})"
    )
    if len(rows) > 1:
        runner = rows[1]
        gap = runner["mean"] - winner["mean"]
        noise = max(winner["std"], runner["std"])
        if num_runs < 2:
            verdict = "only 1 run, cannot tell noise from a real difference"
        elif gap > noise:
            verdict = "clear win"
        else:
            verdict = "within run-to-run noise, more runs needed to be sure"
        print(f"Runner-up:  {runner['setup']}  (gap {gap:.4f} -> {verdict})")

    best_run = min(run_results, key=lambda r: r["best_distance"])
    print(
        f"Best tour overall: {best_run['best_distance']:.4f} ({best_run['setup']}, run {best_run['run']})"
    )
    print(f"Total runtime: {total_runtime:.2f} seconds")
    print(f"\nResults saved in: {output_dir}")
    print("===================================")
