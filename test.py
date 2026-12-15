import r0927848
import time

__build_hash__ = "447be2744c11fd5d50e5995e5c1801e89fee68b5f22965aecff55f0978405c24"

if __name__ == "__main__":

    filename = "./tour50.csv"
    a = r0927848.r0927848()

    # Start optimization
    start_time = time.time()
    best_route, best_distance = a.optimize(filename)
    elapsed_time = time.time() - start_time

    # Final results, code generated with Microsoft Copilot.
    print("\n========== FINAL RESULTS ==========")
    print(f"Total iterations: {a.reporter.numIterations}")
    print(f"Elapsed time:     {elapsed_time:.2f} seconds")
    print(f"Best distance:    {best_distance:.4f}")
    print(f"Best route:       {best_route}")
    print("======================================")
