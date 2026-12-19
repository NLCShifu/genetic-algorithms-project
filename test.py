import r0927848
import time
import numpy as np

__build_hash__ = "447be2744c11fd5d50e5995e5c1801e89fee68b5f22965aecff55f0978405c24"

# code generated with Microsoft Copilot.
if __name__ == "__main__":

    filename = "./tour250.csv"
    num_runs = 3

    distances = []
    runtimes = []
    iterations = []

    best_overall_distance = float("inf")
    best_overall_route = None

    # Multiple runs and statistics, code generated with Microsoft Copilot.
    for run in range(num_runs):

        print(f"\nStarting run {run + 1}/{num_runs}...", flush=True)

        a = r0927848.r0927848()

        start_time = time.time()
        best_route, best_distance = a.optimize(filename)
        elapsed_time = time.time() - start_time

        distances.append(best_distance)
        runtimes.append(elapsed_time)
        iterations.append(a.reporter.numIterations)

        if best_distance < best_overall_distance:
            best_overall_distance = best_distance
            best_overall_route = best_route.copy()

        print(f"Run {run + 1} completed:")
        print(f"  Best distance: {best_distance:.4f}")
        print(f"  Elapsed time: {elapsed_time:.2f} seconds")
        print(f"  Iterations: {a.reporter.numIterations}")

    # Final statistics
    print("\n========== FINAL RESULTS ==========")
    print(f"Number of runs: {num_runs}")
    print(f"Mean distance: {np.mean(distances):.4f}")
    print(f"Median distance: {np.median(distances):.4f}")
    print(f"Standard deviation: {np.std(distances):.4f}")
    print(f"Best distance: {best_overall_distance:.4f}")
    print(f"Mean iterations: {np.mean(iterations):.1f}")
    print(f"Mean runtime: {np.mean(runtimes):.2f} seconds")
    print(f"Total runtime: {np.sum(runtimes):.2f} seconds")
    print(f"Best route: {best_overall_route}")
    print("===================================")
