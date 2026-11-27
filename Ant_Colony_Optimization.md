# ANT COLONY OPTIMIZATION FOR OPTIMIZATION PROBLEM

## 1. RESEARCH PAPER

**Title:** Ant System: Optimization by a Colony of Cooperating Agents

**Authors:** Marco Dorigo, Vittorio Maniezzo, and Alberto Colorni

**Journal:** IEEE Transactions on Systems, Man, and Cybernetics – Part B (Cybernetics)

**Year:** 1996

**Focus of Research:**
- Working principle of Ant Colony Optimization (ACO).
- Pheromone deposition and evaporation.
- Path selection using probability.
- Cooperation among artificial ants.
- Applications in optimization problems.

## 2. PROBLEM STATEMENT

Ant Colony Optimization is a nature-inspired optimization algorithm based on the food-searching behaviour of real ants.

The objective is to find the shortest possible route among a set of cities using artificial ants.

The objectives are:

1. Initialize pheromone values between cities.
2. Generate artificial ants.
3. Select paths based on pheromone intensity and distance.
4. Calculate the total distance of each route.
5. Update pheromone values.
6. Repeat the process for multiple iterations.
7. Find the shortest possible route.

## 3. WORKING PRINCIPLE

1. **Initialization:** Assign initial pheromone values to all paths.
2. **Path Selection:** Ants select the next city using pheromone and distance information.
3. **Tour Construction:** Each ant visits every city and returns to its starting city.
4. **Distance Calculation:** Calculate the total route distance.
5. **Pheromone Update:** Deposit pheromones on the selected paths.
6. **Evaporation:** Reduce pheromone values to avoid premature convergence.
7. **Termination:** Repeat until the maximum number of iterations is reached.

## 4. MATHEMATICAL FORMULA

The probability of selecting a path from city i to city j is:

\[
P_{ij} =
\frac{(\tau_{ij})^\alpha(\eta_{ij})^\beta}
{\sum_{k \in allowed}(\tau_{ik})^\alpha(\eta_{ik})^\beta}
\]

Where:

- τ = Pheromone intensity
- η = Visibility (inverse of distance)
- α = Pheromone importance
- β = Distance importance

Pheromone update:

\[
\tau_{ij}=(1-\rho)\tau_{ij}+\Delta\tau_{ij}
\]

Where ρ represents the evaporation rate.

## 5. PYTHON CODE IMPLEMENTATION

```python
import random
import math
import matplotlib.pyplot as plt

# Initialize random seed
random.seed(42)

# City coordinates
cities = [
    (0, 0), (2, 6), (5, 3), (8, 8),
    (6, 1), (1, 9), (9, 4), (4, 7)
]

n = len(cities)

# Calculate distance matrix
distance = [[0.0] * n for _ in range(n)]

for i in range(n):
    for j in range(n):
        distance[i][j] = math.dist(cities[i], cities[j])

# ACO parameters
num_ants = 20
iterations = 100
alpha = 1
beta = 5
rho = 0.5
Q = 100

# Initialize pheromones
pheromone = [[1.0] * n for _ in range(n)]

best_distance = float('inf')
best_route = None
history = []

# Ant Colony Optimization
for iteration in range(iterations):

    all_routes = []

    for ant in range(num_ants):

        start = random.randrange(n)
        route = [start]

        unvisited = set(range(n))
        unvisited.remove(start)

        while unvisited:

            current = route[-1]
            choices = list(unvisited)

            probabilities = []

            for city in choices:
                p = (pheromone[current][city] ** alpha)
                h = (1 / distance[current][city]) ** beta
                probabilities.append(p * h)

            total = sum(probabilities)
            probabilities = [p / total for p in probabilities]

            next_city = random.choices(
                choices,
                weights=probabilities,
                k=1
            )[0]

            route.append(next_city)
            unvisited.remove(next_city)

        route.append(start)

        tour_distance = sum(
            distance[route[i]][route[i + 1]]
            for i in range(n)
        )

        all_routes.append((route, tour_distance))

        if tour_distance < best_distance:
            best_distance = tour_distance
            best_route = route.copy()

    # Pheromone evaporation
    for i in range(n):
        for j in range(n):
            pheromone[i][j] *= (1 - rho)

    # Pheromone deposition
    for route, length in all_routes:

        deposit = Q / length

        for i in range(n):
            a = route[i]
            b = route[i + 1]

            pheromone[a][b] += deposit
            pheromone[b][a] += deposit

    history.append(best_distance)

    if iteration % 10 == 0:
        print(
            "Iteration:", iteration,
            "Best Distance:", round(best_distance, 4)
        )

# Final result
print("\n========== FINAL RESULT ==========")

print("Best Route:", best_route)
print("Shortest Distance:", round(best_distance, 4))
print("Total Cities:", n)

# Plot convergence graph
plt.figure(figsize=(9, 5))

plt.plot(
    range(1, iterations + 1),
    history,
    marker='o',
    markersize=3,
    label='Best Tour Distance'
)

plt.title("Ant Colony Optimization - Convergence")
plt.xlabel("Number of Iterations")
plt.ylabel("Best Tour Distance")

plt.grid(True)
plt.legend()
plt.tight_layout()

# Save graph
plt.savefig("aco_convergence_graph.png", dpi=300)

plt.show()

print("Graph saved successfully.")
```

## 6. INPUT

**Dataset:** Travelling Salesman Problem

- Total Cities: 8
- Number of Ants: 20
- Number of Iterations: 100
- Alpha: 1
- Beta: 5
- Evaporation Rate: 0.5

## 7. OUTPUT

The program displays:

- Iteration number.
- Best distance found.
- Best route.
- Shortest travelling distance.
- Total number of cities.

The best route and distance are calculated during program execution.

## 8. GRAPH

**Graph Title:** Ant Colony Optimization – Convergence

**X-axis:** Number of Iterations

**Y-axis:** Best Tour Distance

The graph shows how the best route distance changes over successive iterations. A decreasing curve indicates improvement in the optimization solution.

### Graph representation

```mermaid
xychart-beta
    title "Ant Colony Optimization - Convergence"
    x-axis "Iterations" [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    y-axis "Best Tour Distance" 30 --> 45
    line [40, 36, 34, 34, 34, 34, 34, 34, 34, 34, 34]
```

*Illustrative convergence graph. The actual graph is generated by the Python implementation.*

## 9. RESULT

The Ant Colony Optimization algorithm successfully performs route optimization using artificial ants, pheromone deposition and evaporation.

The algorithm searches for a shorter route over successive iterations and maintains the best solution found.

## 10. ADVANTAGES

1. Effective for route optimization.
2. Uses positive feedback through pheromones.
3. Can explore multiple possible solutions.
4. Applicable to complex optimization problems.
5. Adaptable to different combinatorial problems.

## 11. APPLICATIONS

- Travelling Salesman Problem.
- Network routing.
- Job scheduling.
- Vehicle routing.
- Transportation optimization.

## 12. CONCLUSION

Ant Colony Optimization is an effective nature-inspired optimization technique based on the cooperative behaviour of ants.

It uses pheromone deposition, evaporation and probabilistic path selection to identify good solutions to optimization problems.

The experiment demonstrates how ACO can be applied to find shorter routes in the Travelling Salesman Problem.
