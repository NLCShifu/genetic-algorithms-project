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

    def selection(self, k, population, D, r):
        """
        Tournament selection with replacement.

        Parameters
        ----------
        k : int
            Tournament size.
        population : ndarray
            Current population.
        D : ndarray
            Distance matrix.
        r : float
            Fraction of population selected.

        Returns
        -------
        tuple
            Selected parents and objective values.
        """
        n_selected = int(r * population.shape[0])
        selected = []
        selected_scores = []
        for _ in range(n_selected):
            idx = np.random.choice(population.shape[0], size=k, replace=True)
            contestants = population[idx]
            scores = population_distance(contestants, D)
            winner = np.argmax(scores)
            selected.append(contestants[winner].copy())
            selected_scores.append(scores[winner])

        return (np.asarray(selected, dtype=np.int64), np.asarray(selected_scores))

    def recombination(self, parents, objectives, c):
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
        chromosome_length = parents.shape[1]
        for child_idx in range(c):
            pair_idx = child_idx % n_pairs
            parent1 = parents[2 * pair_idx]
            parent2 = parents[2 * pair_idx + 1]
            child = np.full(chromosome_length, -1, dtype=np.int64)
            cut1, cut2 = sorted(np.random.choice(chromosome_length, 2, replace=False))

            # Copy middle segment from parent1
            child[cut1 : cut2 + 1] = parent1[cut1 : cut2 + 1]
            used = set(child[cut1 : cut2 + 1])
            insert_pos = (cut2 + 1) % chromosome_length
            for city in parent2:
                if city not in used:
                    child[insert_pos] = city
                    insert_pos = (insert_pos + 1) % chromosome_length

            children.append(child)

        return np.asarray(children, dtype=np.int64)

    def mutation(self, population, mp, m_max):
        """
        Inversion mutation.

        Select two cut points and reverse
        the segment between them.
        """
        p = population.shape[0]
        n_mutations = int(mp * p)
        if n_mutations == 0:
            return population

        selected_individuals = np.random.choice(p, size=n_mutations, replace=False)
        for idx in selected_individuals:
            chromosome = population[idx]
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
        """
        scores = population_distance(population, D)
        order = np.argsort(scores)[::-1]
        keep = order[:target_size]
        return population[keep]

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
        k=25,
        r=0.5,
        c=500,
        mp=0.2,
        ep=0.0,
        tol=1e-5,
        patience=200,
        max_iter=2000,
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
        r : float
            Selection ratio.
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
        population = self.distance_matrix.init_population(p)
        stable_iterations = 0
        previous_best = None

        # Iteration to be sure it does not run forever.
        while max_iter > 0:
            max_iter -= 1

            # =====================================
            # Selection
            # =====================================
            parents, objectives = self.selection(k=k, population=population, D=D, r=r)

            # =====================================
            # Recombination (OX)
            # =====================================
            children = self.recombination(parents, objectives, c)
            if children.shape[0] > 0:
                population = np.vstack((population, children))

            # =====================================
            # Elimination
            # Return to original population size
            # =====================================
            population = self.elimination(population, D, p)

            # =====================================
            # Elitism (top 1%)
            # =====================================
            scores = population_distance(population, D)
            elite_count = 0  # max(1, int(0.001 * p))
            elite_idx = np.argsort(scores)[::-1][:elite_count]
            elite_individuals = population[elite_idx].copy()

            # =====================================
            # Mutation (Inversion Mutation)
            # =====================================
            m_max = max(1, int(0.10 * population.shape[1]))
            population = self.mutation(population, mp, m_max)

            # =====================================
            # Restore elites
            # =====================================
            mutation_scores = population_distance(population, D)
            worst_idx = np.argsort(mutation_scores)[:elite_count]
            population[worst_idx] = elite_individuals

            # Reporting

            meanObjective = 0.0
            bestObjective = 0.0
            bestSolution = np.array([0, 1, 2, 3, 4, 5, 6])

            final_scores = population_distance(population, D)
            best_idx = np.argmax(final_scores)
            meanObjective = np.mean(final_scores)
            bestSolution = population[best_idx]
            bestObjective = -final_scores[best_idx]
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
