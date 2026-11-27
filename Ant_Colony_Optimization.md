# ANT COLONY OPTIMIZATION FOR OPTIMIZATION PROBLEM

## 1. RESEARCH PAPER

**Title:** Ant System: Optimization by a Colony of Cooperating Agents

**Authors:** Marco Dorigo, Vittorio Maniezzo, and Alberto Colorni

**Journal:** IEEE Transactions on Systems, Man, and Cybernetics – Part B (Cybernetics)

**Year:** 1996

**Volume:** 26, Issue 1, Pages 29–41

**DOI:** https://doi.org/10.1109/3477.484436

### Focus of Research
- Working principle of Ant Colony Optimization (ACO).
- Pheromone deposition and evaporation.
- Probabilistic path selection.
- Cooperation among artificial ants.
- Applications in combinatorial optimization.

## 2. PROBLEM STATEMENT

Ant Colony Optimization is a nature-inspired optimization algorithm based on the food-searching behaviour of real ants.

The objective is to find the shortest possible route among a set of cities using artificial ants.

The main objectives are:

1. Initialize pheromone values between cities.
2. Allow ants to construct possible routes.
3. Calculate the distance of each route.
4. Update pheromone values based on the quality of routes.
5. Evaporate pheromones to avoid premature convergence.
6. Repeat the process for multiple iterations.
7. Identify the shortest route.

## 3. WORKING PRINCIPLE

1. **Initialization:** Assign initial pheromone values to all paths.
2. **Path Selection:** Ants select the next city based on pheromone intensity and distance.
3. **Tour Construction:** Each ant visits every city exactly once and returns to its starting city.
4. **Distance Calculation:** Calculate the total distance travelled by each ant.
5. **Pheromone Update:** Increase pheromone on shorter routes.
6. **Evaporation:** Reduce existing pheromone values.
7. **Termination:** Repeat until the maximum number of iterations is reached.

## 4. MATHEMATICAL FORMULA

The probability of an ant selecting a path from city i to city j is:

\[
P_{ij}=\frac{(\tau_{ij})^\alpha(\eta_{ij})^\beta}
{\sum_{k\in allowed}(\tau_{ik})^\alpha(\eta_{ik})^\beta}
\]

Where:

- \(\tau_{ij}\) = Pheromone intensity.
- \(\eta_{ij}\) = Visibility (inverse of distance).
- \(\alpha\) = Importance of pheromone.
- \(\beta\) = Importance of distance.

Pheromone update:

\[
\tau_{ij}=(1-\rho)\tau_{ij}+\Delta\tau_{ij}
\]

Where \(\rho\) represents the pheromone evaporation rate.

## 5. PYTHON CODE IMPLEMENTATION

The implementation below demonstrates ACO using the Travelling Salesman Problem (TSP).

```python
import random
import math
import matplotlib.pyplot as plt

random.seed(42)

# City coordinates
cities = [
    (0, 0), (2, 6), (5, 3), (8, 8),
    (6, 1), (1, 9), (9, 4), (4, 7)
]

n = len(cities)

# Calculate distance between cities
distance = [[0] * n for _ in range(n)]

for i in range(n):
    for j in range(n):
        distance[i][j] = math.dist(cities[i], cities[j])

# ACO parameters
ants = 20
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

for iteration in range(iterations):

    all_routes = []

    for ant in range(ants):

        start = random.randrange(n)
        route = [start]
        unvisited = set(range(n))
        unvisited.remove(start)

        while unvisited:

            current = route[-1]
            choices = list(unvisited)

            probabilities = [
                (pheromone[current][j] ** alpha) *
                ((1 / distance[current][j]) ** beta)
                for j in choices
            ]

            total = sum(probabilities)
            probabilities = [p / total for p in probabilities]

            next_city = random.choices(
                choices, weights=probabilities, k=1
            )[0]

            route.append(next_city)
            unvisited.remove(next_city)

        route.append(start)

        length = sum(
            distance[route[i]][route[i + 1]]
            for i in range(n)
        )

        all_routes.append((route, length))

        if length < best_distance:
            best_distance = length
            best_route = route[:]

    # Pheromone evaporation
    for i in range(n):
        for j in range(n):
            pheromone[i][j] *= (1 - rho)

    # Pheromone deposit
    for route, length in all_routes:
        deposit = Q / length

        for i in range(n):
            a = route[i]
            b = route[i + 1]
            pheromone[a][b] += deposit
            pheromone[b][a] += deposit

    history.append(best_distance)

    if iteration % 10 == 0:
        print("Iteration:", iteration,
              "Best Distance:", round(best_distance, 2))

print("\nBEST RESULT")
print("Best Route:", best_route)
print("Shortest Distance:", round(best_distance, 2))

# Plot convergence graph
plt.figure(figsize=(9, 5))
plt.plot(history, marker='o', markersize=3)
plt.title("Ant Colony Optimization - Convergence")
plt.xlabel("Number of Iterations")
plt.ylabel("Best Tour Distance")
plt.grid(True)
plt.tight_layout()
plt.show()
```

## 6. INPUT

- Problem: Travelling Salesman Problem.
- Number of cities: 8.
- Number of ants: 20.
- Number of iterations: 100.
- Pheromone importance (alpha): 1.
- Distance importance (beta): 5.
- Evaporation rate: 0.5.

## 7. EXPECTED OUTPUT

The program displays:

- Iteration number.
- Best distance found.
- Best route.
- Shortest tour distance.

The algorithm searches for shorter routes over successive iterations.

## 8. GRAPH

**Graph Title:** Ant Colony Optimization – Convergence

**X-axis:** Number of Iterations

**Y-axis:** Best Tour Distance

The graph illustrates how the best route distance changes as the algorithm progresses. A decreasing curve indicates improvement in the solution.

## 9. RESULT

The Ant Colony Optimization algorithm successfully finds a short route using artificial ants, pheromone deposition and pheromone evaporation.

The best route is selected based on the minimum total travelling distance.

## 10. CONCLUSION

Ant Colony Optimization is an effective nature-inspired optimization technique. It uses cooperation among artificial ants to find good solutions to complex optimization problems.

It is widely applicable to route optimization, scheduling, network routing and other combinatorial optimization problems.
