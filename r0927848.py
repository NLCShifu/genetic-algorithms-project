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


class DistanceMatrix:
    """
    Distance matrix object.
    """

    def __init__(self, csv_path):
        file = open(csv_path)
        self.D = np.loadtxt(file, delimiter=",")
        file.close()

    def init_population(self, p, optimize=False):
        """
        Initialize a random population.

        Parameters
        ----------
        p : int
            Population size.
        optimize : bool, optional
            Reserved for future connectivity-aware initialization.

        Returns
        -------
        ndarray
            Population of shape (p, n-1).
        """
        n = self.D.shape[0]
        population = np.empty((p, n - 1), dtype=np.int64)
        base = np.arange(1, n, dtype=np.int64)
        for i in range(p):
            population[i] = np.random.permutation(base)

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
        ep=0.0,
        tol=1e-5,
        patience=200,
        max_iter=5000,
        alpha=None,
        beta=None,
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

        # Print the setup of this run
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
        print("===========================")

        population = self.distance_matrix.init_population(p)
        scores = population_distance(population, D)
        stable_iterations = 0
        previous_best = None

        # Iteration to be sure it does not run forever.
        while max_iter > 0:
            max_iter -= 1

            # Selection
            parents, objectives = self.selection(
                k, population, scores, n_selected=2 * c
            )
            m_max = max(2, int(max_seg_length * population.shape[1]))
            # children = self.recombination(
            #     parents, objectives, c, alpha=alpha, beta=beta
            # )
            # children = self.mutation(children, mp, m_max)  # mutate offspring only
            # population, scores = self.elimination(
            #     np.vstack((population, children)), D, p
            # )

            # ALTERNATIVE: mutate entire population (including parents)

            children = self.recombination(
                parents, objectives, c, alpha=alpha, beta=beta
            )
            children = self.mutation(children, mp, m_max)

            mutants = self.mutation(
                population.copy(), 1.0, m_max
            )  # mutated copies of parents
            pool = np.vstack((population, children, mutants))
            population, scores = self.elimination(pool, D, p)

            # Reporting
            best_idx = np.argmax(scores)
            meanObjective = np.mean(scores)
            bestSolution = np.concatenate(([0], population[best_idx]))
            bestObjective = -scores[best_idx]
            timeLeft = self.reporter.report(meanObjective, bestObjective, bestSolution)
            if timeLeft < 0:
                break

            # Convergence check
            scores = population_distance(population, D)
            current_best = np.max(scores)
            converged, stable_iterations = self.convergence_check(
                current_best, previous_best, stable_iterations, tol, patience
            )

            previous_best = current_best
            if converged:
                break

            # Return best solution

        return bestSolution, bestObjective
