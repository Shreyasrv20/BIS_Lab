# ANT COLONY OPTIMIZATION FOR THE TRAVELLING SALESMAN PROBLEM

## 1. RESEARCH PAPER DETAILS

**Title:** Ant System: Optimization by a Colony of Cooperating Agents

**Authors:** Marco Dorigo, Vittorio Maniezzo, and Alberto Colorni

**Journal:** IEEE Transactions on Systems, Man, and Cybernetics, Part B:
Cybernetics

**Year:** 1996

**Method:** Ant Colony Optimization (ACO), specifically the Ant System
approach.

### Focus of Research

-   Working principle of Ant Colony Optimization.
-   Pheromone deposition and evaporation.
-   Cooperation among artificial ants.
-   Finding optimal paths.
-   Applications in optimization problems.

**Research paper:** Ant System: Optimization by a Colony of Cooperating
Agents (IEEE publication).

## 2. PROBLEM STATEMENT

Ant Colony Optimization is a population-based optimization technique
inspired by the food-searching behaviour of real ants. Artificial ants
construct possible solutions by moving between locations. Pheromone
trails guide their choices: paths that are part of shorter tours receive
more pheromone, making them more attractive to ants in later iterations.

The objective is to implement Ant Colony Optimization to solve the
Travelling Salesman Problem (TSP).

The algorithm aims to: 1. Generate a set of artificial ants. 2. Allow
each ant to construct a tour by visiting every city once. 3. Calculate
the distance between cities. 4. Use pheromone trails and distance
information to guide city selection. 5. Update pheromone levels based on
the tours constructed by ants. 6. Evaporate old pheromone trails. 7.
Repeat the process and find the shortest tour discovered.

## 3. OBJECTIVE

The objective is to find the shortest possible closed tour that:

-   Starts from a city.
-   Visits every other city exactly once.
-   Returns to the starting city.
-   Minimizes the total travel distance.

For a tour containing cities (c_1,c_2,`\ldots`{=tex},c_n), its total
distance is the sum of the distances between consecutive cities,
including the return from the last city to the first.

## 4. INPUT PARAMETERS

  Parameter                          Value
  -------------------------------- -------
  Number of cities                       8
  Number of ants                         8
  Maximum iterations                    50
  Pheromone importance (alpha)         1.0
  Distance importance (beta)           3.0
  Evaporation rate (rho)               0.5
  Pheromone deposit constant (Q)       100
  Random seed                           42

### City Coordinates

  City      X    Y
  ------ ---- ----
  0        10   20
  1        20   40
  2        30   10
  3        40   30
  4        50   20
  5        60   40
  6        70   10
  7        80   30

## 5. PYTHON CODE IMPLEMENTATION

Save the program as `ant_colony.py`.

``` python
import numpy as np
import random
import matplotlib.pyplot as plt

random.seed(42)
np.random.seed(42)

# City coordinates
cities = np.array([
    [10, 20],
    [20, 40],
    [30, 10],
    [40, 30],
    [50, 20],
    [60, 40],
    [70, 10],
    [80, 30]
])

n = len(cities)

# Calculate distance matrix
distances = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        distances[i][j] = np.linalg.norm(
            cities[i] - cities[j]
        )

# ACO parameters
num_ants = 8
iterations = 50
alpha = 1.0
beta = 3.0
rho = 0.5
Q = 100

# Initialize pheromone trails
pheromone = np.ones((n, n))

# Calculate the total length of a tour
def tour_length(tour):
    total = 0

    for i in range(len(tour)):
        current_city = tour[i]
        next_city = tour[(i + 1) % len(tour)]
        total += distances[current_city][next_city]

    return total

# Select the next city using pheromone and distance
def select_next_city(current_city, unvisited):
    probabilities = []

    for city in unvisited:
        tau = pheromone[current_city][city] ** alpha
        eta = (1.0 / distances[current_city][city]) ** beta
        probabilities.append(tau * eta)

    probabilities = np.array(probabilities)
    probabilities /= probabilities.sum()

    return random.choices(
        unvisited,
        weights=probabilities,
        k=1
    )[0]

# Store best solution
best_tour = None
best_distance = float("inf")
best_distance_history = []

# Main ACO loop
for iteration in range(iterations):

    all_tours = []

    # Each ant constructs one complete tour
    for ant in range(num_ants):

        start_city = random.randrange(n)
        tour = [start_city]
        unvisited = list(range(n))
        unvisited.remove(start_city)

        while unvisited:
            current_city = tour[-1]
            next_city = select_next_city(
                current_city, unvisited
            )

            tour.append(next_city)
            unvisited.remove(next_city)

        distance = tour_length(tour)
        all_tours.append((tour, distance))

        if distance < best_distance:
            best_distance = distance
            best_tour = tour.copy()

    # Pheromone evaporation
    pheromone *= (1 - rho)

    # Pheromone deposition
    for tour, distance in all_tours:
        deposit = Q / distance

        for i in range(n):
            city_a = tour[i]
            city_b = tour[(i + 1) % n]

            pheromone[city_a][city_b] += deposit
            pheromone[city_b][city_a] += deposit

    best_distance_history.append(best_distance)

    if iteration % 10 == 0:
        print(
            f"Iteration {iteration}: "
            f"Best Distance = {best_distance:.4f}"
        )

# Final result
print("\n========== FINAL RESULT ==========")
print("Best Path:", best_tour + [best_tour[0]])
print("Shortest Distance:", round(best_distance, 4))

# Plot convergence graph
plt.figure(figsize=(9, 5))

plt.plot(
    range(1, iterations + 1),
    best_distance_history,
    marker="o",
    markersize=3,
    label="Best Tour Distance"
)

plt.xlabel("Iterations")
plt.ylabel("Best Tour Distance")
plt.title("Ant Colony Optimization - TSP Convergence")
plt.legend()
plt.grid(True)

plt.savefig("aco_convergence_graph.png", dpi=300)
plt.show()
```

## 6. ALGORITHM PARAMETERS

  -----------------------------------------------------------------------
  Parameter                           Description
  ----------------------------------- -----------------------------------
  Number of ants                      Number of artificial ants
                                      constructing tours in each
                                      iteration.

  Iterations                          Number of times the colony
                                      constructs tours and updates
                                      pheromones.

  Alpha (α)                           Controls the importance of existing
                                      pheromone trails.

  Beta (β)                            Controls the importance of the
                                      distance to the next city.

  Rho (ρ)                             Pheromone evaporation rate.

  Q                                   Constant used to determine the
                                      amount of pheromone deposited.
  -----------------------------------------------------------------------

### Working Principle

1.  **Initialization:** Set initial pheromone values on all city-to-city
    edges.
2.  **Tour construction:** Each ant starts at a city and selects
    unvisited cities using pheromone strength and distance.
3.  **Distance calculation:** Calculate the total length of each
    completed tour, including the return to the starting city.
4.  **Evaporation:** Reduce existing pheromone values using the
    evaporation rate.
5.  **Deposition:** Add pheromone to the edges used by each ant. Shorter
    tours deposit more pheromone because the deposit is proportional to
    (Q / L), where (L) is the tour length.
6.  **Iteration:** Repeat tour construction and pheromone updating.
7.  **Best solution:** Return the shortest tour found during the search.

## 7. EXPECTED OUTPUT

The program displays the best tour distance at selected iterations and
the final best tour.

``` text
Iteration 0: Best Distance = ...
Iteration 10: Best Distance = ...
Iteration 20: Best Distance = ...
Iteration 30: Best Distance = ...
Iteration 40: Best Distance = ...

========== FINAL RESULT ==========
Best Path: [...]
Shortest Distance: ...

Graph saved as aco_convergence_graph.png
```

**Note:** The exact distances and best path are produced when the
program is run. They should not be assumed from this illustrative output
format.

## 8. GRAPH

**Graph Title:** Ant Colony Optimization - TSP Convergence

**X-axis:** Number of Iterations

**Y-axis:** Best Tour Distance

The graph shows the best tour distance found by the algorithm as the
iterations progress.

-   A decreasing line indicates that the algorithm has discovered a
    shorter tour.
-   A flat line indicates that no better tour has been found during
    those iterations.
-   The best-so-far distance cannot increase because the algorithm
    retains the shortest tour discovered.

The following is an illustrative convergence pattern, not measured
output from the program.

``` mermaid
xychart-beta
    title "ACO - Illustrative Convergence"
    x-axis "Iterations" [0, 10, 20, 30, 40, 50]
    y-axis "Best Tour Distance" 0 --> 250
    line [220, 190, 175, 165, 165, 165]
```

The actual graph is generated by running the Python program and is saved
as `aco_convergence_graph.png`.

## 9. RESULT

The Ant Colony Optimization algorithm constructs tours using artificial
ants and improves its search through pheromone deposition and pheromone
evaporation.

The best-so-far tour distance is recorded over successive iterations.
The algorithm returns the shortest tour discovered during the
experiment.

## 10. CONCLUSION

Ant Colony Optimization is a nature-inspired optimization technique
based on the cooperative behaviour of ants. Pheromone trails help
artificial ants share information about promising paths. Pheromone
evaporation prevents the search from relying indefinitely on older
trails, while pheromone deposition encourages the reuse of better
routes.

ACO can be applied to routing, scheduling, and other combinatorial
optimization problems.

**Important:** This is an educational implementation of the Ant System
approach for the Travelling Salesman Problem, based on the 1996 research
paper. It is not a reproduction of the paper's original experimental
results.
