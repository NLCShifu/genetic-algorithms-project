import time

import numpy as np
from numba import jit, njit, prange, set_num_threads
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


# Candidate-list construction generated with Microsoft Copilot.
def build_candidate_lists(D, k=10):
    """
    Build nearest predecessor and successor lists.
    predecessors[B]: cities F minimizing D[F, B]
    successors[C]: cities G minimizing D[C, G]
    Infinite edges and self-connections are excluded.
    Returns
    -------
    tuple
        (predecessors, successors), each of shape (n, k).
        Missing candidates are represented by -1.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    n = D.shape[0]
    count = min(k, n - 1)
    predecessors = np.full((n, k), -1, dtype=np.int64)
    successors = np.full((n, k), -1, dtype=np.int64)
    for city in range(n):
        # =====================================
        # Nearest predecessors of city
        # =====================================
        pred_distances = D[:, city].copy()
        pred_distances[~np.isfinite(pred_distances)] = np.inf
        pred_distances[city] = np.inf
        nearest_pred = np.argpartition(pred_distances, count - 1)[:count]
        nearest_pred = nearest_pred[np.argsort(pred_distances[nearest_pred])]
        nearest_pred = nearest_pred[np.isfinite(pred_distances[nearest_pred])]
        predecessors[city, : len(nearest_pred)] = nearest_pred
        # =====================================
        # Nearest successors of city
        # =====================================
        succ_distances = D[city, :].copy()
        succ_distances[~np.isfinite(succ_distances)] = np.inf
        succ_distances[city] = np.inf
        nearest_succ = np.argpartition(succ_distances, count - 1)[:count]
        nearest_succ = nearest_succ[np.argsort(succ_distances[nearest_succ])]
        nearest_succ = nearest_succ[np.isfinite(succ_distances[nearest_succ])]
        successors[city, : len(nearest_succ)] = nearest_succ
    return predecessors, successors


# Parallel-ready Or-opt generated with Microsoft Copilot.
@njit
def or_opt_lso(tour, D, predecessors, successors, max_passes=5):
    """
    Candidate-list Or-opt for asymmetric TSP.
    Moves segments of 1 to 3 cities without reversing them.
    Uses both:
    - Nearest predecessors of B (F -> B)
    - Nearest successors of C (C -> G)
    Uses O(1) edge-delta evaluation.
    """
    n = tour.shape[0]
    if n < 2:
        return tour
    positions = np.empty(D.shape[0], dtype=np.int64)
    positions[0] = -1
    for i in range(n):
        positions[tour[i]] = i
    # Duplicate detection generated with Microsoft Copilot.
    checked = np.zeros(n + 1, dtype=np.int32)
    stamp = 0
    for _ in range(max_passes):
        improved = False
        for length in range(1, min(3, n - 1) + 1):
            for start in range(n - length + 1):
                end = start + length - 1
                A = 0 if start == 0 else tour[start - 1]
                B = tour[start]
                C = tour[end]
                E = 0 if end == n - 1 else tour[end + 1]
                # Fixed edges for this segment
                old1 = D[A, B]
                old2 = D[C, E]
                new1 = D[A, E]
                # Store segment without array allocation
                s1 = tour[start]
                s2 = tour[start + 1] if length >= 2 else -1
                s3 = tour[start + 2] if length == 3 else -1
                # Track insertion positions already checked
                stamp += 1
                # Check predecessor and successor candidates
                segment_improved = False
                for candidate_type in range(2):
                    if candidate_type == 0:
                        candidate_count = predecessors.shape[1]
                    else:
                        candidate_count = successors.shape[1]
                    for candidate_idx in range(candidate_count):
                        if candidate_type == 0:
                            # Insert after F
                            F = predecessors[B, candidate_idx]
                            if F == -1:
                                continue
                            insert_after = positions[F]
                        else:
                            # Insert before G
                            G = successors[C, candidate_idx]
                            if G == -1:
                                continue
                            insert_after = n - 1 if G == 0 else positions[G] - 1
                        # Ignore invalid insertion positions
                        if insert_after < -1 or insert_after >= n:
                            continue
                        # Avoid duplicate insertion positions
                        checked_idx = insert_after + 1
                        if checked[checked_idx] == stamp:
                            continue
                        checked[checked_idx] = stamp
                        # Cannot insert within or adjacent to segment
                        if start - 1 <= insert_after <= end:
                            continue
                        F = 0 if insert_after == -1 else tour[insert_after]
                        G = 0 if insert_after == n - 1 else tour[insert_after + 1]
                        old3 = D[F, G]
                        new2 = D[F, B]
                        new3 = D[C, G]
                        # Finite-penalty edge delta
                        old_cost = old1 + old2 + old3
                        new_cost = new1 + new2 + new3
                        if new_cost >= old_cost - 1e-12:
                            continue
                        # =====================================
                        # Apply relocation
                        # =====================================
                        if insert_after < start:
                            for i in range(start - 1, insert_after, -1):
                                tour[i + length] = tour[i]
                            new_start = insert_after + 1
                        else:
                            for i in range(end + 1, insert_after + 1):
                                tour[i - length] = tour[i]
                            new_start = insert_after - length + 1
                        # Restore segment
                        tour[new_start] = s1
                        if length >= 2:
                            tour[new_start + 1] = s2
                        if length == 3:
                            tour[new_start + 2] = s3
                        # Update affected city positions
                        lo = min(start, new_start)
                        hi = max(end, new_start + length - 1)
                        for i in range(lo, hi + 1):
                            positions[tour[i]] = i
                        improved = True
                        segment_improved = True
                        # Stop checking candidates for this segment
                        break
                    if segment_improved:
                        break
        if not improved:
            break
    return tour


# Two-thread Or-opt application generated with Microsoft Copilot.
@njit(parallel=True)
def apply_or_opt_lso(
    children,
    D,
    predecessors,
    successors,
    probability=0.1,
    max_passes=5,
):
    """
    Apply Or-opt to children in parallel.
    Each child is optimized independently.
    """
    for i in prange(children.shape[0]):
        if np.random.random() < probability:
            or_opt_lso(
                children[i],
                D,
                predecessors,
                successors,
                max_passes,
            )
    return children


class DistanceMatrix:
    """
    Distance matrix object.
    """

    # Finite distance penalty generated with Microsoft Copilot.
    def __init__(self, csv_path):
        self.original_D = np.loadtxt(csv_path, delimiter=",")

        n = self.original_D.shape[0]

        # Get finite distances
        finite_values = self.original_D[np.isfinite(self.original_D)]

        if finite_values.size == 0:
            raise ValueError("Distance matrix contains no finite distances")

        if np.any(finite_values < 0):
            raise ValueError("This penalty calculation requires nonnegative distances")

        # Maximum finite edge distance
        max_distance = np.max(finite_values)

        # Penalty larger than any possible finite tour cost
        self.penalty = (n + 1) * max_distance

        # Replace infinite distances with finite penalty
        self.D = self.original_D.copy()
        self.D[~np.isfinite(self.D)] = self.penalty

    # Mixed greedy/random initialization generated with Microsoft Copilot.
    def init_population(
        self,
        p,
        greedy_ratio=0.2,
        predecessors=None,
        successors=None,
    ):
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
                    if (
                        not visited[city]
                        and self.original_D[current_city, city] < best_distance
                    ):
                        best_distance = self.original_D[current_city, city]
                        best_city = city

                if best_city == -1:
                    # Dead end: every unvisited city is unreachable; take a random one
                    unvisited = np.flatnonzero(~visited)
                    best_city = unvisited[np.random.randint(len(unvisited))]

                tour[j] = best_city
                visited[best_city] = True
                current_city = best_city

            # Rotate tour so city 0 is first
            zero_idx = np.where(tour == 0)[0][0]
            rotated_tour = np.roll(tour, -zero_idx)

            # Store chromosome without city 0
            greedy_tour = rotated_tour[1:].copy()
            if predecessors is not None and successors is not None:
                greedy_tour = or_opt_lso(
                    greedy_tour,
                    self.D,
                    predecessors,
                    successors,
                    max_passes=5,
                )
            population[i] = greedy_tour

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
        # Own generator for diversity measurement (reseeded in optimize)
        self.diversity_rng = np.random.default_rng(0)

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
        rng = self.diversity_rng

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

    # Tour feasibility check generated with Microsoft Copilot.
    def check_feasibility(self, tour):
        """
        Check whether a tour contains forbidden edges.

        Accepts a chromosome without city 0 or a full tour
        beginning with city 0.

        Returns
        -------
        tuple
            (is_feasible, forbidden_edges)
        """
        D = self.distance_matrix.original_D

        if tour[0] == 0:
            route = tour
        else:
            route = np.concatenate(([0], tour))

        full_route = np.concatenate((route, [0]))

        forbidden_edges = 0

        for i in range(len(full_route) - 1):
            if not np.isfinite(D[full_route[i], full_route[i + 1]]):
                forbidden_edges += 1

        return forbidden_edges == 0, forbidden_edges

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
        c=0.25,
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
        lso_probability=1,
        # New elimination parameters
        elimination_method="best",
        q=10,
        # New restart parameters
        restart=False,
        restart_interval=100,
        restart_threshold=0.1,
        restart_keep_ratio=0.1,
        restart_mutation_passes=5,
        convergence=False,
        candidate_k=10,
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
        # Build candidate lists once per optimization run
        predecessors, successors = build_candidate_lists(
            self.distance_matrix.original_D,
            k=candidate_k,
        )
        # Limit Numba parallel execution to two threads
        set_num_threads(2)
        n_children = int(c * p)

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
            print(f"Or-opt probability: {lso_probability}")
            print(f"Or-opt candidate list size: {candidate_k}")
            print("Or-opt threads: 2")
            print(f"Restart enabled: {restart}")

            if restart:
                print(f"Restart interval: {restart_interval}")
                print(f"Restart threshold: {restart_threshold}")
                print(f"Restart keep ratio: {restart_keep_ratio}")
                print(f"Restart mutation passes: {restart_mutation_passes}")
            print(f"Infinite edge penalty: {self.distance_matrix.penalty:.2f}")
            print(
                f"Forbidden edges: "
                f"{np.sum(~np.isfinite(self.distance_matrix.original_D))}"
            )
            print("===========================")

        # Seed the diversity generator from numpy's global state, so runs with
        # the same np.random.seed measure diversity (and restart) identically
        self.diversity_rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))

        population = self.distance_matrix.init_population(
            p,
            greedy_ratio=greedy_ratio,
            predecessors=predecessors,
            successors=successors,
        )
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
                "time": time.time() - self.reporter.startTime,
                "uniqueness": float(uniqueness),
                "edge_diversity": float(edge_diversity),
                "best_distance": float(-np.max(scores)),
                "mean_distance": float(-np.mean(scores)),
            }

            self.test_history.append(entry)

            print(
                f"Gen {generation:5d} | "
                f"Time: {entry['time']:6.1f}s | "
                f"Best: {entry['best_distance']:12.4f} | "
                f"Mean: {entry['mean_distance']:12.4f} | "
                f"Unique: {uniqueness:.4f} | "
                f"Edges: {edge_diversity:.4f}"
            )

        m_max = max(2, int(max_seg_length * population.shape[1]))

        generation = 0
        # Iteration to be sure it does not run forever.
        while True:

            # Test mode: log population statistics at fixed intervals
            if test_mode and generation % log_interval == 0:
                log_population(generation)

            # Diversity-based restart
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
                k, population, scores, n_selected=2 * n_children
            )

            # Recombination and mutation
            children = self.recombination(
                parents, objectives, n_children, alpha=alpha, beta=beta
            )
            children = self.mutation(children, mp, m_max)

            children = apply_or_opt_lso(
                children,
                D,
                predecessors,
                successors,
                probability=lso_probability,
                max_passes=5,
            )

            mutants = self.mutation(
                population.copy(), 1, m_max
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

            # Convergence check => no more convergence as time limited
            if not restart and convergence:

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

            generation += 1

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
