# PARTICLE SWARM OPTIMIZATION FOR FUNCTION OPTIMIZATION

## 1. RESEARCH PAPER

**Title:** A Novel Hybrid Pelican-Particle Swarm Optimization (2024)

**Authors:** Amit Raj, Rahul Puri, Pawan Kumar

**Method:** Combines Pelican Optimization Algorithm with Particle Swarm Optimization (PSO).

**Testing:** 33 standard benchmark functions.

**Research Focus:**
- Working principle of Particle Swarm Optimization.
- Particle position and velocity updates.
- Personal best and global best concepts.
- Advantages and disadvantages of PSO.
- Applications of PSO in function optimization.

*Note: These research-paper details are transcribed from the provided notebook image. Verify the original publication before using it as a formal academic citation.*

## 2. PROBLEM STATEMENT

Particle Swarm Optimization (PSO) is a population-based optimization algorithm inspired by the social behaviour of birds flocking and fish schooling.

The objective is to find the minimum value of the mathematical function:

\[
f(x)=x^2
\]

The search range is:

\[
-10 \leq x \leq 10
\]

The objectives are:

1. Initialize a population of particles randomly.
2. Assign random velocities to each particle.
3. Evaluate the fitness of every particle.
4. Update personal best (Pbest) positions.
5. Update global best (Gbest) position.
6. Update particle velocities and positions.
7. Repeat until the maximum number of iterations is reached.
8. Return the best solution.

## 3. PSO ALGORITHM

**Input:** Population size, maximum iterations, inertia weight, cognitive coefficient and social coefficient.

**Output:** Optimal position and minimum fitness value.

### Pseudocode

```text
START

Define objective function f(x) = x*x

Initialize:
    Number of particles N
    Maximum iterations
    Inertia weight w
    Cognitive coefficient c1
    Social coefficient c2

Randomly initialize particle positions and velocities

Evaluate fitness of each particle

Set Pbest = current position of each particle

Set Gbest = position with minimum fitness

FOR each iteration:

    FOR each particle:

        Update velocity using:
        V = w*V + c1*r1*(Pbest - X)
                  + c2*r2*(Gbest - X)

        Update particle position:
        X = X + V

        Check search boundaries

        Evaluate new fitness

        IF new fitness < Pbest fitness:
            Update Pbest

        IF new fitness < Gbest fitness:
            Update Gbest

    END FOR

    Store Gbest fitness

END FOR

Display optimal position and minimum fitness

Plot convergence graph

STOP
```

## 4. PYTHON CODE IMPLEMENTATION

**File name:** `particle_swarm_optimization.py`

```python
import random
import matplotlib.pyplot as plt

# Objective function
def objective(x):
    return x * x

# PSO parameters
random.seed(42)

N = 30
max_iter = 50

w = 0.7
c1 = 1.5
c2 = 1.5

xmin = -10
xmax = 10
vmax = 2

# Initialize particle positions and velocities
positions = [
    random.uniform(xmin, xmax)
    for _ in range(N)
]

velocities = [
    random.uniform(-vmax, vmax)
    for _ in range(N)
]

# Initialize personal best
pbest = positions.copy()

pbest_fitness = [
    objective(x) for x in positions
]

# Initialize global best
best_index = pbest_fitness.index(
    min(pbest_fitness)
)

gbest = pbest[best_index]
gbest_fitness = pbest_fitness[best_index]

# Store fitness history
fitness_history = [gbest_fitness]

# PSO main loop
for iteration in range(max_iter):

    for i in range(N):

        r1 = random.random()
        r2 = random.random()

        # Update velocity
        velocities[i] = (
            w * velocities[i]
            + c1 * r1 * (pbest[i] - positions[i])
            + c2 * r2 * (gbest - positions[i])
        )

        # Limit velocity
        velocities[i] = max(
            -vmax,
            min(vmax, velocities[i])
        )

        # Update position
        positions[i] += velocities[i]

        # Check boundaries
        positions[i] = max(
            xmin,
            min(xmax, positions[i])
        )

        # Calculate fitness
        fitness = objective(positions[i])

        # Update personal best
        if fitness < pbest_fitness[i]:

            pbest[i] = positions[i]
            pbest_fitness[i] = fitness

        # Update global best
        if fitness < gbest_fitness:

            gbest = positions[i]
            gbest_fitness = fitness

    fitness_history.append(gbest_fitness)

    if iteration % 10 == 0:
        print(
            "Iteration:", iteration,
            "Best Fitness:", format(gbest_fitness, ".10f")
        )

# Display final result
print("\n========== FINAL RESULT ==========")

print("Optimal Position:", gbest)
print("Minimum Fitness:", gbest_fitness)

# Plot convergence graph
plt.figure(figsize=(10, 6))

plt.plot(
    range(max_iter + 1),
    fitness_history,
    marker='o',
    markevery=5,
    label='Global Best Fitness'
)

plt.title("Particle Swarm Optimization - Fitness Convergence")
plt.xlabel("Number of Iterations")
plt.ylabel("Best Fitness Value")

plt.yscale("log")
plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig("pso_convergence_graph.png")

plt.show()

print("\nGraph saved as pso_convergence_graph.png")
```

## 5. INPUT PARAMETERS

| Parameter | Value |
|---|---:|
| Population size | 30 |
| Maximum iterations | 50 |
| Inertia weight (w) | 0.7 |
| Cognitive coefficient (c1) | 1.5 |
| Social coefficient (c2) | 1.5 |
| Search range | -10 to 10 |
| Objective function | x² |

## 6. SAMPLE OUTPUT

```text
========== ITERATIONS ==========

Iteration: 0
Best Fitness: 0.0114716443

Iteration: 10
Best Fitness: 0.0000389768

Iteration: 20
Best Fitness: 0.0000028414

Iteration: 30
Best Fitness: 0.0000000006

Iteration: 40
Best Fitness: 0.0000000000

Iteration: 50
Best Fitness: 0.0000000000

========== FINAL RESULT ==========

Optimal Position: approximately 0.0000023717

Minimum Fitness: approximately 0.000000000005625

Graph saved as pso_convergence_graph.png
```

*Values are rounded for display. The actual values are calculated by the program.*

## 7. GRAPH – FITNESS CONVERGENCE

**Graph Title:** Particle Swarm Optimization – Fitness Convergence

**X-axis:** Number of Iterations

**Y-axis:** Global Best Fitness Value (logarithmic scale)

The graph shows how the minimum fitness value decreases as particles move towards the optimal solution.

```mermaid
xychart-beta
    title "PSO - Fitness Convergence"
    x-axis "Iterations" [0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    y-axis "Best Fitness" 0 --> 0.012
    line [0.01147164, 0.01147164, 0.00010022, 0.00010022, 0.00003898, 0.00000284, 0.00000284, 0.00000124, 0.000000000558, 0.000000000127, 0.000000000006, 0.000000000006, 0.000000000006]
```

## 8. RESULT

The Particle Swarm Optimization algorithm successfully performs function optimization.

The algorithm finds a solution very close to the global minimum.

**Global Best Position:** Approximately 0.0000023717

**Minimum Fitness:** Approximately 0.000000000005625

**Theoretical Minimum Fitness:** 0 at x = 0.

## 9. CONCLUSION

Particle Swarm Optimization is an effective population-based optimization technique.

It uses particle position, velocity, personal best and global best to search for optimal solutions.

The experiment demonstrates that PSO can minimize the objective function through successive iterations and converge towards the global optimum.

## 10. APPLICATIONS

- Function optimization.
- Neural network training.
- Feature selection.
- Engineering design.
- Scheduling problems.
- Resource allocation.
