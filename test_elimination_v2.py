# Elimination comparison test generated with Microsoft Copilot.

import r0927848
import numpy as np
import time
import csv
import json
import os

from datetime import datetime

# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

if __name__ == "__main__":

    filename = "./tour750.csv"

    num_runs = 1

    round_robin_q = 10
    log_interval = 100
    base_seed = 12345

    parameters = {
        "p": 1000,
        "k": 5,
        "c": 0.25,
        "mp": 0.1,
        "max_seg_length": 1,
        "tol": 1e-5,
        "patience": 200,
        "max_iter": 5000,
        "alpha": None,
        "beta": None,
        "greedy_ratio": 0.1,
        "lso_probability": 0.1,
        "restart": False,
        "convergence": False,
        "candidate_k": 10,
    }

    configurations = [
        ("Round Robin", "round_robin"),
        ("Best Tours", "best"),
    ]

    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"elimination_results_{timestamp}"

    os.makedirs(output_dir, exist_ok=True)

    config = {
        "filename": filename,
        "num_runs": num_runs,
        "round_robin_q": round_robin_q,
        "log_interval": log_interval,
        "base_seed": base_seed,
        "parameters": parameters,
        "configurations": configurations,
    }

    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)

    results = []
    all_history = []

    # ========================================================
    # PRINT SETUP ONCE
    # ========================================================

    print("\n========== ELIMINATION EXPERIMENT ==========")
    print(f"Dataset: {filename}")
    print(f"Runs per configuration: {num_runs}")
    print(f"Round-robin q: {round_robin_q}")
    print(f"Logging interval: {log_interval}")

    for key, value in parameters.items():
        print(f"{key}: {value}")

    print("============================================")

    # ========================================================
    # RUN EXPERIMENTS
    # ========================================================

    total_start = time.time()

    for name, elimination_method in configurations:

        print(f"\n========== {name} ==========")

        for run in range(1, num_runs + 1):

            seed = base_seed + run
            np.random.seed(seed)

            print(
                f"\nStarting {name} run {run}/{num_runs}...",
                flush=True,
            )

            solver = r0927848.r0927848()

            start_time = time.time()

            best_route, best_distance = solver.optimize(
                filename,
                **parameters,
                elimination_method=elimination_method,
                q=round_robin_q,
                test_mode=True,
                log_interval=log_interval,
                init_print=False,
            )

            elapsed_time = time.time() - start_time

            # Check feasibility
            feasible, forbidden_edges = solver.check_feasibility(best_route)

            # Save run results
            result = {
                "configuration": name,
                "run": run,
                "seed": seed,
                "best_distance": float(best_distance),
                "feasible": bool(feasible),
                "forbidden_edges": int(forbidden_edges),
                "runtime": float(elapsed_time),
                "iterations": solver.reporter.numIterations,
                "stop_reason": solver.stop_reason,
                "restarts": solver.restart_count,
            }

            results.append(result)

            # Save generation history
            for entry in solver.test_history:

                all_history.append(
                    {
                        "configuration": name,
                        "run": run,
                        **entry,
                    }
                )

            # Save completed runs immediately
            with open(
                os.path.join(output_dir, "runs.csv"),
                "w",
                newline="",
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=list(results[0].keys()),
                )

                writer.writeheader()
                writer.writerows(results)

            # Save generation history immediately
            if all_history:

                with open(
                    os.path.join(output_dir, "history.csv"),
                    "w",
                    newline="",
                ) as f:

                    writer = csv.DictWriter(
                        f,
                        fieldnames=list(all_history[0].keys()),
                    )

                    writer.writeheader()
                    writer.writerows(all_history)

            print("\nRun completed:")
            print(f"Best distance: {best_distance:.4f}")
            print(f"Feasible: {feasible}")
            print(f"Forbidden edges: {forbidden_edges}")
            print(f"Runtime: {elapsed_time:.2f}s")
            print(f"Iterations: {solver.reporter.numIterations}")
            print(f"Stop reason: {solver.stop_reason}")

    # ========================================================
    # SUMMARY STATISTICS
    # ========================================================

    summaries = []

    print("\n================ ELIMINATION COMPARISON ================")

    print(
        f"{'Configuration':<15}"
        f"{'Mean Dist':>14}"
        f"{'Std':>12}"
        f"{'Best':>14}"
        f"{'Mean Gen':>12}"
        f"{'Feasible':>10}"
    )

    print("-" * 77)

    for name, _ in configurations:

        subset = [r for r in results if r["configuration"] == name]

        distances = np.array([r["best_distance"] for r in subset])

        iterations = np.array([r["iterations"] for r in subset])

        feasible_count = sum(r["feasible"] for r in subset)

        summary = {
            "configuration": name,
            "mean_distance": float(np.mean(distances)),
            "std_distance": float(np.std(distances)),
            "best_distance": float(np.min(distances)),
            "mean_iterations": float(np.mean(iterations)),
            "feasible_runs": feasible_count,
            "total_runs": len(subset),
        }

        summaries.append(summary)

        print(
            f"{name:<15}"
            f"{summary['mean_distance']:14.4f}"
            f"{summary['std_distance']:12.4f}"
            f"{summary['best_distance']:14.4f}"
            f"{summary['mean_iterations']:12.1f}"
            f"{feasible_count:>6}/{len(subset):<3}"
        )

    # ========================================================
    # AVERAGE PER LOGGED GENERATION
    # ========================================================

    average_history = []

    print("\n================ GENERATION AVERAGES ================")

    for name, _ in configurations:

        print(f"\n{name}")

        print(
            f"{'Gen':>6}"
            f"{'Runs':>6}"
            f"{'Best':>14}"
            f"{'Mean':>14}"
            f"{'Unique':>12}"
            f"{'Edges':>12}"
        )

        print("-" * 64)

        subset = [e for e in all_history if e["configuration"] == name]

        generations = sorted(set(e["generation"] for e in subset))

        for generation in generations:

            entries = [e for e in subset if e["generation"] == generation]

            avg = {
                "configuration": name,
                "generation": generation,
                "runs": len(entries),
                "best_distance": float(np.mean([e["best_distance"] for e in entries])),
                "mean_distance": float(np.mean([e["mean_distance"] for e in entries])),
                "uniqueness": float(np.mean([e["uniqueness"] for e in entries])),
                "edge_diversity": float(
                    np.mean([e["edge_diversity"] for e in entries])
                ),
            }

            average_history.append(avg)

            print(
                f"{generation:6d}"
                f"{avg['runs']:6d}"
                f"{avg['best_distance']:14.4f}"
                f"{avg['mean_distance']:14.4f}"
                f"{avg['uniqueness']:12.4f}"
                f"{avg['edge_diversity']:12.4f}"
            )

    # ========================================================
    # SAVE SUMMARY
    # ========================================================

    with open(
        os.path.join(output_dir, "summary.csv"),
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(summaries[0].keys()),
        )

        writer.writeheader()
        writer.writerows(summaries)

    # ========================================================
    # SAVE GENERATION AVERAGES
    # ========================================================

    if average_history:

        with open(
            os.path.join(output_dir, "averages.csv"),
            "w",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(average_history[0].keys()),
            )

            writer.writeheader()
            writer.writerows(average_history)

    total_runtime = time.time() - total_start

    print("\n======================================================")
    print(f"Total runtime: {total_runtime:.2f}s")
    print(f"Results saved to: {output_dir}")
    print("======================================================")
