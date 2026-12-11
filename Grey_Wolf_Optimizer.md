# GREY WOLF OPTIMIZER FOR FUNCTION MINIMIZATION

## 1. RESEARCH PAPER DETAILS

**Title:** A Systematic Review of Applying Grey Wolf Optimizer, its
Variants, and its Developments in Different Internet of Things
Applications

**Authors:** Mohammad H. Nadimi-Shahraki and Hoda Zamani

**Journal:** Internet of Things

**Year:** 2024 (please confirm against the paper's first page)

**Method:** Grey Wolf Optimizer (GWO), a swarm-intelligence
metaheuristic.

### Focus of Research

-   Working principle of the Grey Wolf Optimizer.
-   Social hierarchy of wolves: alpha, beta, delta and omega.
-   GWO variants and their improvements.
-   Applications of GWO in Internet of Things (IoT) systems.

**Original algorithm:** Mirjalili, Mirjalili and Lewis, "Grey Wolf
Optimizer", Advances in Engineering Software, 2014.

**Research paper:** A systematic review of GWO, its variants and
developments in IoT applications (Internet of Things journal).

## 2. PROBLEM STATEMENT

The Grey Wolf Optimizer is a population-based optimization technique
inspired by the leadership hierarchy and hunting behaviour of grey
wolves. The three best wolves (alpha, beta and delta) guide the rest of
the pack (omega wolves) towards the prey, which represents the optimal
solution.

The objective is to implement the Grey Wolf Optimizer to minimize a
benchmark objective function (the Sphere function).

The algorithm aims to:

1.  Define the objective function and the search boundaries.
2.  Initialize a population of grey wolves randomly.
3.  Evaluate the fitness of all wolves.
4.  Identify the alpha, beta and delta wolves (the three best solutions).
5.  Update the parameter `a` and the coefficient vectors A and C.
6.  Move every wolf using the positions of alpha, beta and delta.
7.  Repeat until the maximum number of iterations is reached.
8.  Return the alpha wolf as the best solution.

## 3. OBJECTIVE

The objective is to find the position x = (x_1, ..., x_d) within the
search boundaries that minimizes

f(x) = x_1^2 + x_2^2 + ... + x_d^2

The global minimum of the Sphere function is f(x) = 0 at x = (0, ..., 0).

## 4. INPUT PARAMETERS

  Parameter                          Value
  -------------------------------- -------
  Objective function                Sphere
  Population size (N)                    20
  Maximum iterations (MAX_ITER)          50
  Dimensions                              5
  Lower bound                           -10
  Upper bound                            10
  Parameter a                 2 to 0 (linear)
  Random seed                            42

## 5. PYTHON CODE IMPLEMENTATION

Save the program as `grey_wolf.py`.

``` python
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42)

# Objective function: Sphere function (minimization)
def objective_function(x):
    return np.sum(x ** 2)

# Parameters
population_size = 20
max_iter = 50
dim = 5
lower_bound = -10.0
upper_bound = 10.0

# Initialize positions of N grey wolves randomly
positions = np.random.uniform(
    lower_bound, upper_bound, (population_size, dim)
)

# Evaluate fitness of all wolves
fitness = np.array([objective_function(w) for w in positions])

# Identify alpha, beta and delta (three best wolves)
def get_leaders(positions, fitness):
    order = np.argsort(fitness)
    return (
        positions[order[0]].copy(), fitness[order[0]],
        positions[order[1]].copy(), fitness[order[1]],
        positions[order[2]].copy(), fitness[order[2]],
    )

alpha_pos, alpha_fit, beta_pos, beta_fit, delta_pos, delta_fit = \
    get_leaders(positions, fitness)

best_fitness_history = []

iteration = 1
while iteration <= max_iter:

    # Parameter a decreases linearly from 2 to 0
    a = 2 - 2 * iteration / max_iter

    for i in range(population_size):
        # Random values A1, A2, A3 and C1, C2, C3
        A1 = 2 * a * np.random.rand(dim) - a
        A2 = 2 * a * np.random.rand(dim) - a
        A3 = 2 * a * np.random.rand(dim) - a
        C1 = 2 * np.random.rand(dim)
        C2 = 2 * np.random.rand(dim)
        C3 = 2 * np.random.rand(dim)

        # Distance from alpha, beta and delta wolves
        D_alpha = np.abs(C1 * alpha_pos - positions[i])
        D_beta = np.abs(C2 * beta_pos - positions[i])
        D_delta = np.abs(C3 * delta_pos - positions[i])

        # New positions using alpha, beta and delta wolves
        X1 = alpha_pos - A1 * D_alpha
        X2 = beta_pos - A2 * D_beta
        X3 = delta_pos - A3 * D_delta

        # Update wolf position by averaging the three positions
        positions[i] = (X1 + X2 + X3) / 3

        # Check boundary conditions
        positions[i] = np.clip(positions[i], lower_bound, upper_bound)

    # Evaluate fitness of all wolves
    fitness = np.array([objective_function(w) for w in positions])

    # Update alpha, beta and delta wolves
    for i in range(population_size):
        if fitness[i] < alpha_fit:
            delta_fit, delta_pos = beta_fit, beta_pos.copy()
            beta_fit, beta_pos = alpha_fit, alpha_pos.copy()
            alpha_fit, alpha_pos = fitness[i], positions[i].copy()
        elif fitness[i] < beta_fit:
            delta_fit, delta_pos = beta_fit, beta_pos.copy()
            beta_fit, beta_pos = fitness[i], positions[i].copy()
        elif fitness[i] < delta_fit:
            delta_fit, delta_pos = fitness[i], positions[i].copy()

    best_fitness_history.append(alpha_fit)

    if iteration % 10 == 0 or iteration == 1:
        print(f"Iteration {iteration}: Best Fitness = {alpha_fit:.6e}")

    iteration += 1

print("\n========== FINAL RESULT ==========")
print("Best Position (Alpha Wolf):", np.round(alpha_pos, 6))
print("Minimum Fitness Value:", f"{alpha_fit:.6e}")

plt.figure(figsize=(9, 5))
plt.plot(range(1, max_iter + 1), best_fitness_history,
         marker="o", markersize=3, label="Best Fitness (Alpha)")
plt.yscale("log")
plt.xlabel("Iterations")
plt.ylabel("Best Fitness Value")
plt.title("Grey Wolf Optimizer - Convergence")
plt.legend()
plt.grid(True)
plt.savefig("gwo_convergence_graph.png", dpi=300)
print("\nGraph saved as gwo_convergence_graph.png")
```

## 6. ALGORITHM PARAMETERS

  -----------------------------------------------------------------------
  Parameter                           Description
  ----------------------------------- -----------------------------------
  Population size (N)                 Number of grey wolves (candidate
                                      solutions).

  MAX_ITER                            Number of iterations the pack
                                      hunts for.

  Lower / upper bounds                Limits of the search space.

  Alpha (α)                           Best solution found so far.

  Beta (β)                            Second-best solution.

  Delta (δ)                           Third-best solution.

  Omega (ω)                           Remaining wolves, which follow the
                                      three leaders.

  a                                   Decreases linearly from 2 to 0:
                                      a = 2 - 2 * iteration / MAX_ITER.
                                      Controls exploration vs.
                                      exploitation.

  A = 2a·r1 - a                       Random coefficient. |A| > 1 makes
                                      wolves diverge (exploration);
                                      |A| < 1 makes them converge on the
                                      prey (exploitation).

  C = 2·r2                            Random weight that emphasizes or
                                      de-emphasizes the leader's
                                      influence.
  -----------------------------------------------------------------------

### Working Principle

1.  **Initialization:** Define the objective function, population size,
    maximum iterations and bounds. Place N wolves randomly in the search
    space.
2.  **Fitness evaluation:** Evaluate the objective function for every
    wolf.
3.  **Leader selection:** The best three wolves become alpha, beta and
    delta. All others are omega.
4.  **Parameter update:** Calculate a = 2 - 2 * iteration / MAX_ITER and
    generate random values A1, A2, A3 and C1, C2, C3.
5.  **Distance calculation:** For each leader, D = |C · X_leader - X|.
6.  **Position update:** X1 = X_alpha - A1·D_alpha,
    X2 = X_beta - A2·D_beta, X3 = X_delta - A3·D_delta. The new
    position is (X1 + X2 + X3) / 3.
7.  **Boundary check:** Positions are clipped to the lower and upper
    bounds.
8.  **Leader update:** Re-evaluate fitness and update alpha, beta, delta.
9.  **Iteration:** Repeat until MAX_ITER is reached, then return alpha.

## 7. EXPECTED OUTPUT

The output below was produced by running the program above with random
seed 42.

``` text
Iteration 1: Best Fitness = 3.802898e+01
Iteration 10: Best Fitness = 3.543293e-03
Iteration 20: Best Fitness = 2.117347e-07
Iteration 30: Best Fitness = 2.291961e-09
Iteration 40: Best Fitness = 5.323744e-10
Iteration 50: Best Fitness = 3.293875e-10

========== FINAL RESULT ==========
Best Position (Alpha Wolf): [-1.e-05 -8.e-06  7.e-06 -7.e-06 -9.e-06]
Minimum Fitness Value: 3.293875e-10

Graph saved as gwo_convergence_graph.png
```

**Note:** These values are from one run with seed 42. Other seeds or
library versions will give different numbers, though the same downward
trend.

## 8. GRAPH

**Graph Title:** Grey Wolf Optimizer - Convergence

**X-axis:** Number of Iterations

**Y-axis:** Best Fitness Value (log scale)

The graph (`gwo_convergence_graph.png`) shows the alpha wolf's fitness
at each iteration.

-   A steep early drop shows the pack exploring and locating the
    promising region (a is large).
-   A flattening curve shows exploitation around the optimum (a is
    small).
-   The curve never rises, because the alpha wolf is only replaced by a
    better solution.

The following uses the measured values from the run above.

``` mermaid
xychart-beta
    title "GWO - Measured Convergence (log10 of best fitness)"
    x-axis "Iterations" [1, 10, 20, 30, 40, 50]
    y-axis "log10(Best Fitness)" -10 --> 2
    line [1.58, -2.45, -6.67, -8.64, -9.27, -9.48]
```

## 9. RESULT

The Grey Wolf Optimizer reduced the Sphere function value from about
38.03 after the first iteration to about 3.29 × 10^-10 after 50
iterations. The alpha wolf converged very close to the true optimum at
the origin (all coordinates about 10^-5).

## 10. CONCLUSION

The Grey Wolf Optimizer is a nature-inspired technique based on the
social hierarchy and hunting strategy of grey wolves. The alpha, beta
and delta wolves guide the search, while the linearly decreasing
parameter `a` moves the pack from exploration to exploitation. GWO needs
few parameters, is simple to implement, and has been applied widely,
including in Internet of Things problems such as routing, node
localization, task scheduling and energy management, as the reviewed
paper surveys.

**Important:** This is an educational implementation of the standard GWO
algorithm on the Sphere benchmark, following the pseudocode in the
notes. It is not a reproduction of the experiments or results in the
review paper, which is a survey and not an algorithm-implementation
paper.

