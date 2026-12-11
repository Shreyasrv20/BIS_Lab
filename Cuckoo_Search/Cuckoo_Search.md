
# CUCKOO SEARCH ALGORITHM FOR OPTIMIZATION PROBLEM

## 1. RESEARCH PAPER DETAILS

**Title:** A Survey on Applications and Variants of the Cuckoo Search
Algorithm

**Authors:** Mohammad Shehab, Ahamad Tajudin Khader, and Mohammed Azmi
Al-Betar

**Journal:** Applied Soft Computing

**Year:** 2017

**Method:** Cuckoo Search (CS)

### Focus of Research

-   Working principle of the Cuckoo Search Algorithm.
-   Brood parasitism behaviour of cuckoo birds.
-   Levy flights for generating new solutions.
-   Discovery probability and abandonment of nests.
-   Applications and variants of Cuckoo Search in optimization problems.

### Research Paper Description

The research paper presents a review of the Cuckoo Search Algorithm, a
nature-inspired optimization algorithm based on the brood-parasitic
behaviour of some cuckoo bird species. The algorithm uses nests to
represent candidate solutions. New solutions are generated using Levy
flights, and solutions are selected based on their fitness. A fraction
of poor nests is abandoned with a discovery probability and replaced by
new solutions.

## 2. PROBLEM STATEMENT

Cuckoo Search is a nature-inspired optimization technique based on the
breeding behaviour of cuckoo birds. In the algorithm, each nest
represents a candidate solution. New solutions are generated using Levy
flights. Better solutions are retained, while some nests are abandoned
according to the discovery probability.

The objective is to implement the Cuckoo Search Algorithm to find the
minimum value of an objective function.

The algorithm aims to:

1.  Initialize a population of nests randomly.
2.  Evaluate the fitness of all nests.
3.  Generate a new solution using Levy flight.
4.  Select a random nest.
5.  Replace the selected nest if the new solution is better.
6.  Abandon a fraction of nests according to the discovery probability.
7.  Generate new solutions for abandoned nests.
8.  Keep the best nest and repeat until the maximum number of iterations
    is reached.

## 3. OBJECTIVE FUNCTION

The objective function used for this educational demonstration is:

\[ f(x) = x\^2 \]

**Search Range:** (-10 `\leq `{=tex}x `\leq 10`{=tex})

**Objective:** Minimize the objective function.

The minimum value is:

\[ x = 0,`\qquad `{=tex}f(0)=0 \]

This objective function is selected for demonstrating the algorithm. It
is not specified as the experimental objective in the cited survey
paper.

## 4. INPUT PARAMETERS

  Parameter                          Value
  ---------------------------- -----------
  Number of nests (N)                   25
  Discovery probability (Pa)          0.25
  Maximum iterations                   100
  Levy flight step scale               0.1
  Levy exponent (β)                    1.5
  Search range                   -10 to 10
  Random seed                           42

## 5. PYTHON CODE IMPLEMENTATION

Save the program as `cuckoo_search.py`.

``` python
import numpy as np
import matplotlib.pyplot as plt

# Objective function: minimize x^2
def objective(x):
    return x ** 2

# Parameters
N = 25
Pa = 0.25
MAX_ITER = 100
LOWER = -10
UPPER = 10
BETA = 1.5
STEP_SCALE = 0.1

np.random.seed(42)

# Generate a Levy flight step using Mantegna's method
def levy_flight(beta):
    sigma_u = (
        np.math.gamma(1 + beta)
        * np.sin(np.pi * beta / 2)
        / (
            np.math.gamma((1 + beta) / 2)
            * beta
            * 2 ** ((beta - 1) / 2)
        )
    ) ** (1 / beta)

    u = np.random.normal(0, sigma_u)
    v = np.random.normal(0, 1)

    return u / (abs(v) ** (1 / beta))

# Initialize nests randomly
nests = np.random.uniform(LOWER, UPPER, N)

# Evaluate initial fitness
fitness = np.array([objective(x) for x in nests])

# Store best fitness at every iteration
best_fitness_history = []

# Find initial best nest
best_index = np.argmin(fitness)
best_nest = nests[best_index]
best_fitness = fitness[best_index]

# Main Cuckoo Search loop
for iteration in range(MAX_ITER):

    # Generate new solutions using Levy flights
    for i in range(N):
        step = levy_flight(BETA)

        new_solution = (
            nests[i]
            + STEP_SCALE * step * (nests[i] - best_nest)
        )

        new_solution = np.clip(
            new_solution, LOWER, UPPER
        )

        # Select a random nest
        j = np.random.randint(N)

        # Replace selected nest if new solution is better
        if objective(new_solution) < fitness[j]:
            nests[j] = new_solution
            fitness[j] = objective(new_solution)

    # Abandon a fraction of nests
    abandon_count = int(Pa * N)
    abandon_indices = np.random.choice(
        N, abandon_count, replace=False
    )

    # Generate new solutions for abandoned nests
    for index in abandon_indices:
        nests[index] = np.random.uniform(LOWER, UPPER)
        fitness[index] = objective(nests[index])

    # Keep track of the best nest
    current_best_index = np.argmin(fitness)

    if fitness[current_best_index] < best_fitness:
        best_fitness = fitness[current_best_index]
        best_nest = nests[current_best_index]

    best_fitness_history.append(best_fitness)

    if (iteration + 1) % 10 == 0:
        print(
            f"Iteration {iteration + 1}: "
            f"Best Fitness = {best_fitness:.6f}"
        )

# Final result
print("\\n========== FINAL RESULT ==========")
print("Best Solution:", round(best_nest, 6))
print("Minimum Fitness:", round(best_fitness, 6))

# Plot convergence graph
plt.figure(figsize=(9, 5))

plt.plot(
    range(1, MAX_ITER + 1),
    best_fitness_history,
    label="Best Fitness"
)

plt.xlabel("Iterations")
plt.ylabel("Best Fitness Value")
plt.title("Cuckoo Search - Fitness Improvement")
plt.legend()
plt.grid(True)

plt.savefig("cuckoo_search_graph.png", dpi=300)
plt.show()
```

**Compatibility note:** If your Python version does not provide
`np.math`, add `import math` and replace each `np.math.gamma(...)` with
`math.gamma(...)`.

## 6. INPUT PARAMETERS

  -----------------------------------------------------------------------
  Parameter                           Description
  ----------------------------------- -----------------------------------
  N                                   Number of nests or candidate
                                      solutions.

  Pa                                  Probability that a host discovers
                                      an alien egg; a fraction of nests
                                      is abandoned and replaced.

  Maximum iterations                  Maximum number of search
                                      iterations.

  Levy flight                         Random movement used to generate
                                      new candidate solutions.

  β (Beta)                            Levy distribution exponent;
                                      commonly chosen between 1 and 2.

  Search range                        Lower and upper bounds for
                                      candidate solutions.
  -----------------------------------------------------------------------

### Working Principle

1.  **Initialization:** Generate a population of nests randomly within
    the search range.
2.  **Fitness evaluation:** Calculate the objective function value for
    every nest.
3.  **Levy flight:** Generate a new candidate solution using a
    Levy-flight step.
4.  **Nest selection:** Select a random nest and compare its fitness
    with the new solution.
5.  **Replacement:** If the new solution is better, replace the selected
    nest.
6.  **Nest abandonment:** Abandon a fraction of nests according to the
    discovery probability.
7.  **New solutions:** Generate new random solutions for the abandoned
    nests.
8.  **Best solution:** Retain the best solution found and repeat the
    process until the stopping condition is reached.

## 7. EXPECTED OUTPUT

The program displays the best fitness at selected iterations and the
final solution.

``` text
Iteration 10: Best Fitness = ...
Iteration 20: Best Fitness = ...
Iteration 30: Best Fitness = ...
Iteration 40: Best Fitness = ...
Iteration 50: Best Fitness = ...
Iteration 60: Best Fitness = ...
Iteration 70: Best Fitness = ...
Iteration 80: Best Fitness = ...
Iteration 90: Best Fitness = ...
Iteration 100: Best Fitness = ...

========== FINAL RESULT ==========
Best Solution: ...
Minimum Fitness: ...

Graph saved as cuckoo_search_graph.png
```

**Note:** The dots represent values generated when the program is
executed. Exact output values may vary with implementation and random
seed.

## 8. GRAPH

**Graph Title:** Cuckoo Search - Fitness Improvement

**X-axis:** Number of Iterations

**Y-axis:** Best Fitness Value

The graph shows how the best objective-function value changes as the
algorithm runs.

-   A decreasing graph indicates that better solutions with lower
    objective values are being found.
-   A flat graph indicates that no better solution has been found during
    those iterations.
-   The best-so-far fitness cannot increase because the algorithm
    retains the best solution discovered.

The following is an illustrative convergence pattern, not measured
output from the program.

``` mermaid
xychart-beta
    title "Cuckoo Search - Illustrative Convergence"
    x-axis "Iterations" [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    y-axis "Best Fitness Value" 0 --> 100
    line [80, 25, 10, 4, 1.5, 0.7, 0.3, 0.15, 0.08, 0.03, 0.01]
```

The actual graph is generated by running the Python program and is saved
as `cuckoo_search_graph.png`.

## 9. RESULT

The Cuckoo Search Algorithm searches for the minimum value of the
objective function using nests, Levy flights, and nest abandonment.

The best-so-far fitness is recorded over successive iterations. For the
objective function (f(x)=x\^2), the algorithm aims to find a solution
close to (x=0), where the minimum fitness is 0.

## 10. CONCLUSION

Cuckoo Search is a nature-inspired optimization algorithm based on the
brood-parasitic behaviour of cuckoo birds. It generates new candidate
solutions using Levy flights and improves the population by retaining
better solutions. The discovery probability controls the abandonment and
replacement of some nests.

The algorithm can be applied to different optimization problems in
engineering, scheduling, and other areas.

**Important:** This is an educational implementation of the Cuckoo
Search method for minimizing (f(x)=x\^2). The cited paper is a survey of
applications and variants of Cuckoo Search; this program does not
reproduce the paper's original experiments or results.
