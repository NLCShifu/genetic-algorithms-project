import numpy as np
from numba import jit
import Reporter


@jit(nopython=True)
def candidate_distance(candidate, D):
    """
    Compute the negative tour length of a single candidate.

    Tour format:
        0 -> candidate -> 0

    Parameters
    ----------
    candidate : ndarray
        Permutation of cities [1, ..., n-1].
    D : ndarray
        Distance matrix.

    Returns
    -------
    float
        Negative tour distance.
    """
    total = 0.0
    total += D[0, candidate[0]]
    for i in range(candidate.shape[0] - 1):
        total += D[candidate[i], candidate[i + 1]]

    total += D[candidate[-1], 0]
    return -total


@jit(nopython=True)
def population_distance(population, D):
    """
    Compute objective values for an entire population.

    Parameters
    ----------
    population : ndarray
        Population of shape (p, n-1).
    D : ndarray
        Distance matrix.

    Returns
    -------
    ndarray
        Objective values.
    """
    p = population.shape[0]
    scores = np.empty(p)
    for i in range(p):
        scores[i] = candidate_distance(population[i], D)

    return scores


# Relocate local search generated with Microsoft Copilot.
@jit(nopython=True)
def relocate_lso(tour, D, max_improvements=5, max_attempts=30):
    """
    Randomized first-improvement relocate local search.

    Removes one city and inserts it at another position.
    Only accepts improving moves.

    Parameters
    ----------
    tour : ndarray
        Chromosome containing cities 1,...,n-1.
    D : ndarray
        Distance matrix.
    max_improvements : int
        Maximum number of accepted improvements.
    max_attempts : int
        Maximum number of relocation attempts.

    Returns
    -------
    ndarray
        Improved tour (modified in place).
    """
    n = len(tour)

    if n < 2:
        return tour

    best_score = candidate_distance(tour, D)
    improvements = 0

    for _ in range(max_attempts):

        i = np.random.randint(0, n)
        j = np.random.randint(0, n)

        if i == j:
            continue

        candidate = tour.copy()
        city = candidate[i]

        # Remove city and insert at position j
        if i < j:
            for k in range(i, j):
                candidate[k] = candidate[k + 1]
        else:
            for k in range(i, j, -1):
                candidate[k] = candidate[k - 1]

        candidate[j] = city

        # Accept only improving moves
        new_score = candidate_distance(candidate, D)

        if new_score > best_score + 1e-12:
            tour[:] = candidate
            best_score = new_score
            improvements += 1

            if improvements >= max_improvements:
                break

    return tour


@jit(nopython=True)
def apply_relocate_lso(
    children, D, probability=0.1, max_improvements=5, max_attempts=30
):
    """
    Apply relocate LSO independently to children
    with the specified probability.
    """
    for i in range(children.shape[0]):
        if np.random.random() < probability:
            relocate_lso(children[i], D, max_improvements, max_attempts)

    return children


class DistanceMatrix:
    """
    Distance matrix object.
    """

    def __init__(self, csv_path):
        file = open(csv_path)
        self.D = np.loadtxt(file, delimiter=",")
        file.close()

    # Mixed greedy/random initialization generated with Microsoft Copilot.
    def init_population(self, p, greedy_ratio=0.2):
        """
        Initialize population using greedy and random tours.

        Parameters
        ----------
        p : int
            Population size.
        greedy_ratio : float
            Number of greedy tours as a fraction of the number of cities
            (0 to 1), each from a different start city. Capped at p.

        Returns
        -------
        ndarray
            Population of shape (p, n-1).
        """
        if not 0.0 <= greedy_ratio <= 1.0:
            raise ValueError("greedy_ratio must be between 0 and 1")

        n = self.D.shape[0]
        population = np.empty((p, n - 1), dtype=np.int64)

        n_greedy = min(p, int(n * greedy_ratio))

        # Different start cities, so the greedy tours are all different
        start_cities = np.random.choice(n, n_greedy, replace=False)

        # Greedy initialization
        for i in range(n_greedy):

            # Start from a random city
            start_city = start_cities[i]

            tour = np.empty(n, dtype=np.int64)
            visited = np.zeros(n, dtype=np.bool_)

            tour[0] = start_city
            visited[start_city] = True

            current_city = start_city

            # Build nearest-neighbor tour
            for j in range(1, n):

                best_city = -1
                best_distance = float("inf")

                for city in range(n):
                    if not visited[city] and self.D[current_city, city] < best_distance:
                        best_distance = self.D[current_city, city]
                        best_city = city

                tour[j] = best_city
                visited[best_city] = True
                current_city = best_city

            # Rotate tour so city 0 is first
            zero_idx = np.where(tour == 0)[0][0]
            rotated_tour = np.roll(tour, -zero_idx)

            # Store chromosome without city 0
            population[i] = rotated_tour[1:]

        # Random initialization
        base = np.arange(1, n, dtype=np.int64)

        for i in range(n_greedy, p):
            population[i] = np.random.permutation(base)

        # Shuffle population to mix greedy and random tours
        np.random.shuffle(population)

        return population


class r0927848:
    """
    Evolutionary Traveling Salesman Problem solver.
    """

    def __init__(self):
        self.distance_matrix = None
        self.reporter = Reporter.Reporter(self.__class__.__name__)

    def objective_function(self, candidates, D):
        """
        Evaluate candidate(s).

        Parameters
        ----------
        candidates : ndarray
            Either a single candidate or multiple candidates.
        D : ndarray
            Distance matrix.

        Returns
        -------
        float
            Negative distance for a single candidate.

        OR

        tuple
            (best_index, best_objective)
        """
        if candidates.ndim == 1:
            return candidate_distance(candidates, D)

        scores = population_distance(candidates, D)
        best_idx = np.argmax(scores)
        return best_idx, scores[best_idx]

    # Population diversity measurement generated with Microsoft Copilot.
    def population_diversity(self, population, n_pairs=200):
        p, n = population.shape
        rng = np.random.default_rng()

        # 1. Uniqueness: fraction of distinct tours
        uniqueness = np.unique(population, axis=0).shape[0] / p

        # 2. Edge diversity: average edge distance between tours
        total_distance = 0.0

        for _ in range(n_pairs):
            i, j = rng.choice(p, 2, replace=False)

            tour1 = np.concatenate(([0], population[i], [0]))
            tour2 = np.concatenate(([0], population[j], [0]))

            # Directed edges, including connections to city 0
            edges1 = set(zip(tour1[:-1], tour1[1:]))
            edges2 = set(zip(tour2[:-1], tour2[1:]))

            # Fraction of edges in tour1 absent from tour2
            edge_distance = 1.0 - len(edges1 & edges2) / (n + 1)

            total_distance += edge_distance

        edge_diversity = total_distance / n_pairs

        return uniqueness, edge_diversity

    def selection(self, k, population, scores, n_selected):
        idx = np.random.randint(0, population.shape[0], size=(n_selected, k))
        winners = idx[np.arange(n_selected), np.argmax(scores[idx], axis=1)]
        return population[winners].copy(), scores[winners]

    def recombination(self, parents, objectives, c, alpha, beta):
        """
        Order crossover (OX).

        Pairing:
            (0,1)
            (2,3)
            (4,5)
            ...

        Returns
        -------
        ndarray
            Children population.
        """
        children = []
        n_parents = parents.shape[0]
        if n_parents < 2:
            return np.empty((0, parents.shape[1]), dtype=np.int64)

        n_pairs = n_parents // 2
        L = parents.shape[1]

        if alpha is None or beta is None:
            lo, hi = 2, L - 1
        else:
            lo = max(2, int(alpha * L))
            hi = min(L - 1, int(beta * L))
            if lo > hi:  # e.g. tiny L or alpha > beta
                lo, hi = 2, L - 1

        for child_idx in range(c):
            pair_idx = child_idx % n_pairs
            parent1 = parents[2 * pair_idx]
            parent2 = parents[2 * pair_idx + 1]
            child = np.full(L, -1, dtype=np.int64)

            # length and start independently
            seg_len = np.random.randint(lo, hi + 1)
            start = np.random.randint(0, L)  # 0 .. L-1
            seg_pos = (start + np.arange(seg_len)) % L  # wraps if needed
            end = (start + seg_len - 1) % L

            child[seg_pos] = parent1[seg_pos]
            used = set(parent1[seg_pos])
            insert_pos = (end + 1) % L
            for k in range(L):
                city = parent2[(end + 1 + k) % L]
                if city not in used:
                    child[insert_pos] = city
                    insert_pos = (insert_pos + 1) % L

            children.append(child)

        return np.asarray(children, dtype=np.int64)

    def mutation(self, population, mp, m_max):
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

    def elimination(self, population, D, target_size):
        """
        Keep the best individuals.

        Parameters
        ----------
        population : ndarray
        D : ndarray
        target_size : int
            Desired population size.

        Returns
        -------
        ndarray
            Reduced population.
        ndarray
            Corresponding scores.
        """
        scores = population_distance(population, D)
        order = np.argsort(scores)[::-1]
        keep = order[:target_size]
        return population[keep], scores[keep]

    # Vectorized round-robin elimination generated with Microsoft Copilot.
    def round_robin_elimination(self, population, D, target_size, q=10):
        """
        Vectorized round-robin elimination.

        Each individual competes against q random opponents.
        Opponents are sampled with replacement, including self.

        A win is awarded when the individual's tour is shorter.
        The target_size individuals with the most wins survive.
        Ties are broken randomly.

        Returns
        -------
        tuple
            (selected_population, selected_scores)
        """
        pool_size = population.shape[0]

        if q < 1:
            raise ValueError("q must be at least 1")

        # Evaluate population once
        scores = population_distance(population, D)

        # Generate all opponent indices at once
        opponents = np.random.randint(0, pool_size, size=(pool_size, q))

        # Compare every individual against its q opponents
        wins = np.sum(scores[:, None] > scores[opponents], axis=1)

        # Random tie-breaking
        random_order = np.random.permutation(pool_size)
        order = random_order[np.argsort(-wins[random_order], kind="stable")]

        # Keep individuals with the most wins
        keep = order[:target_size]

        return population[keep], scores[keep]

    # Diversity-based restart generated with Microsoft Copilot.
    def restart_population(
        self,
        population,
        D,
        keep_ratio=0.1,
        mutation_passes=5,
        m_max=10,
    ):
        """
        Restart population while preserving the best unique tours.

        Parameters
        ----------
        population : ndarray
            Current population.
        D : ndarray
            Distance matrix.
        keep_ratio : float
            Fraction of population preserved as unique elites.
        mutation_passes : int
            Number of mutation passes applied to new individuals.
        m_max : int
            Maximum mutation segment length.

        Returns
        -------
        tuple
            (new_population, new_scores)
        """
        p, n = population.shape

        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError("keep_ratio must be between 0 and 1")

        if mutation_passes < 1:
            raise ValueError("mutation_passes must be at least 1")

        # Evaluate and sort population by quality
        scores = population_distance(population, D)
        order = np.argsort(scores)[::-1]

        # Keep the best unique individuals
        keep_count = max(1, int(p * keep_ratio))

        unique_elites = []
        seen = set()

        for idx in order:
            tour = population[idx]
            key = tuple(tour)

            if key not in seen:
                seen.add(key)
                unique_elites.append(tour.copy())

            if len(unique_elites) >= keep_count:
                break

        elites = np.asarray(unique_elites, dtype=np.int64)

        # Generate the remaining population from elite copies
        new_population = np.empty_like(population)

        elite_count = len(elites)
        new_population[:elite_count] = elites

        remaining = p - elite_count

        if remaining > 0:

            # Sample elite parents with replacement
            parent_indices = np.random.randint(0, elite_count, size=remaining)
            new_population[elite_count:] = elites[parent_indices]

            # Apply several mutation passes to the copies
            for _ in range(mutation_passes):
                new_population[elite_count:] = self.mutation(
                    new_population[elite_count:],
                    mp=1.0,
                    m_max=m_max,
                )

        new_scores = population_distance(new_population, D)

        return new_population, new_scores

    # Convergence check generated with Microsoft Copilot.
    def convergence_check(
        self, current_best, previous_best, stable_iterations, tol, patience
    ):
        if previous_best is None:
            return False, 0

        relative_improvement = (current_best - previous_best) / max(
            abs(previous_best), 1e-12
        )

        if relative_improvement <= tol:
            stable_iterations += 1
        else:
            stable_iterations = 0

        return stable_iterations >= patience, stable_iterations

    def optimize(
        self,
        csv_path,
        p=1000,
        k=5,
        c=500,
        mp=0.1,
        max_seg_length=1,
        tol=1e-5,
        patience=200,
        max_iter=5000,
        alpha=None,
        beta=None,
        init_print=False,
        test_mode=False,
        log_interval=100,
        greedy_ratio=0.1,
        lso_probability=0.1,
        # New elimination parameters
        elimination_method="best",
        q=10,
        # New restart parameters
        restart=False,
        restart_interval=100,
        restart_threshold=0.1,
        restart_keep_ratio=0.1,
        restart_mutation_passes=5,
    ):
        """
        Main optimization loop.

        Parameters
        ----------
        csv_path : str
            Path to distance matrix CSV.
        p : int
            Population size.
        k : int
            Tournament size.
        c : int
            Number of children.
        mp : float
            Mutation ratio.
        ep : float
            Included for compatibility with assignment.
        tol : float
            Relative improvement tolerance.
        patience : int
            Consecutive generations below tolerance before stopping.
        max_iter : int
            Maximum number of generations.

        Returns
        -------
        tuple
            (best_route, best_distance)
        """
        self.distance_matrix = DistanceMatrix(csv_path)
        D = self.distance_matrix.D

        if init_print:
            print("========== SETUP ==========")
            print(f"File:             {csv_path} ({D.shape[0]} cities)")
            print(f"Population (p):   {p}")
            print(f"Tournament (k):   {k}")
            print(f"Children (c):     {c}")
            print(f"Mutation (mp):    {mp}")
            print(f"Max seg length:   {max_seg_length}")
            print(f"OX alpha / beta:  {alpha} / {beta}")
            print(f"Tolerance:        {tol}")
            print(f"Patience:         {patience}")
            print(f"Max iterations:   {max_iter}")
            print(
                f"Greedy initialization: {greedy_ratio * 100:.1f}% of cities "
                f"({min(p, int(D.shape[0] * greedy_ratio))} tours)"
            )
            print(f"Elimination: {elimination_method}")
            print(f"Round-robin q: {q}")
            print(f"Restart enabled: {restart}")

            if restart:
                print(f"Restart interval: {restart_interval}")
                print(f"Restart threshold: {restart_threshold}")
                print(f"Restart keep ratio: {restart_keep_ratio}")
                print(f"Restart mutation passes: {restart_mutation_passes}")
            print("===========================")

        population = self.distance_matrix.init_population(p, greedy_ratio=greedy_ratio)
        scores = population_distance(population, D)
        stable_iterations = 0
        previous_best = None

        # Best tour ever found (independent of what elimination keeps)
        best_ever_solution = None
        best_ever_objective = np.inf

        # Test mode logging generated with Microsoft Copilot.
        self.test_history = []
        self.stop_reason = None

        # Restart tracking generated with Microsoft Copilot.
        self.restart_count = 0

        if elimination_method not in ("best", "round_robin"):
            raise ValueError("Invalid elimination method")

        if restart:
            if restart_interval < 1:
                raise ValueError("restart_interval must be at least 1")

            if not 0.0 <= restart_threshold <= 1.0:
                raise ValueError("restart_threshold must be between 0 and 1")

        if test_mode and log_interval < 1:
            raise ValueError("log_interval must be at least 1")

        def log_population(generation):
            uniqueness, edge_diversity = self.population_diversity(population)

            entry = {
                "generation": generation,
                "uniqueness": float(uniqueness),
                "edge_diversity": float(edge_diversity),
                "best_distance": float(-np.max(scores)),
                "mean_distance": float(-np.mean(scores)),
            }

            self.test_history.append(entry)

            print(
                f"Gen {generation:5d} | "
                f"Best: {entry['best_distance']:12.4f} | "
                f"Mean: {entry['mean_distance']:12.4f} | "
                f"Unique: {uniqueness:.4f} | "
                f"Edges: {edge_diversity:.4f}"
            )

        m_max = max(2, int(max_seg_length * population.shape[1]))
        # Iteration to be sure it does not run forever.
        for generation in range(max_iter):

            # Test mode: log population statistics at fixed intervals
            if test_mode and generation % log_interval == 0:
                log_population(generation)

            # =====================================
            # Diversity-based restart
            # =====================================
            if restart and generation > 0 and generation % restart_interval == 0:

                uniqueness, edge_diversity = self.population_diversity(population)

                if edge_diversity < restart_threshold:

                    population, scores = self.restart_population(
                        population,
                        D,
                        keep_ratio=restart_keep_ratio,
                        mutation_passes=restart_mutation_passes,
                        m_max=m_max,
                    )

                    self.restart_count += 1

                    if test_mode:
                        print(
                            f"\n[RESTART {self.restart_count}] "
                            f"Generation {generation} | "
                            f"Edge diversity: {edge_diversity:.4f}"
                        )

            # Selection
            parents, objectives = self.selection(
                k, population, scores, n_selected=2 * c
            )

            # Recombination and mutation
            children = self.recombination(
                parents, objectives, c, alpha=alpha, beta=beta
            )
            children = self.mutation(children, mp, m_max)

            # Local Search Optimization (Relocate)
            children = apply_relocate_lso(
                children,
                D,
                probability=lso_probability,
                max_improvements=5,
                max_attempts=30,
            )

            mutants = self.mutation(
                population.copy(), 1.0, m_max
            )  # mutated copies of parents
            # =====================================
            # Elimination
            # =====================================
            pool = np.vstack((population, children, mutants))

            if elimination_method == "round_robin":
                population, scores = self.round_robin_elimination(pool, D, p, q=q)
            else:
                population, scores = self.elimination(pool, D, p)

            # =====================================
            # Preserve best individual
            # =====================================
            pool_scores = population_distance(pool, D)
            pool_best_idx = np.argmax(pool_scores)

            pool_best = pool[pool_best_idx]
            pool_best_score = pool_scores[pool_best_idx]

            if pool_best_score > np.max(scores):
                worst_idx = np.argmin(scores)
                population[worst_idx] = pool_best.copy()
                scores[worst_idx] = pool_best_score

            # Reporting
            best_idx = np.argmax(scores)
            meanObjective = np.mean(scores)
            bestSolution = np.concatenate(([0], population[best_idx]))
            bestObjective = -scores[best_idx]
            if bestObjective < best_ever_objective:
                best_ever_objective = bestObjective
                best_ever_solution = bestSolution.copy()
            timeLeft = self.reporter.report(meanObjective, bestObjective, bestSolution)
            if timeLeft < 0:
                self.stop_reason = "Time limit reached"
                break

            # =====================================
            # Convergence check
            # =====================================
            if not restart:

                current_best = np.max(scores)

                converged, stable_iterations = self.convergence_check(
                    current_best,
                    previous_best,
                    stable_iterations,
                    tol,
                    patience,
                )

                previous_best = current_best

                if converged:
                    self.stop_reason = "Convergence reached"
                    break

            # Return best solution

        # After the loop, return the best solution found

        # Maximum iteration stopping condition
        if self.stop_reason is None:
            self.stop_reason = "max_iter"

        # Record final population if it was not already logged
        if test_mode:
            final_generation = self.reporter.numIterations

            if (
                not self.test_history
                or self.test_history[-1]["generation"] != final_generation
            ):
                log_population(final_generation)

            print(f"\nStopped: {self.stop_reason}")
            print(f"Total generations: {final_generation}")
            print(f"Total restarts: {self.restart_count}")

        return best_ever_solution, best_ever_objective
