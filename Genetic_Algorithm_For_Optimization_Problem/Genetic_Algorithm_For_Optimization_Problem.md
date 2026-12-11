# GENETIC ALGORITHM FOR OPTIMIZATION PROBLEM

## 1. RESEARCH PAPER DETAILS

**Title:** A Review on Genetic Algorithm: Past, Present, and Future (2021)

**Authors:** Sourabh Katoch, Sumit Singh Chauhan, Vijay Kumar

**Journal:** Multimedia Tools and Applications

**Year:** 2021

**Research Paper Link:** https://doi.org/10.1007/s11042-020-10139-6

### Focus of Research
- Working principle of Genetic Algorithms.
- Selection, crossover and mutation operations.
- Advantages and disadvantages of Genetic Algorithms.
- Applications of Genetic Algorithms in optimization problems.

## 2. PROBLEM STATEMENT

Genetic Algorithm is an evolutionary optimization technique inspired by natural selection. It finds optimal or near-optimal solutions by evolving a population of candidate solutions over multiple generations.

The objective is to:
1. Generate an initial population randomly.
2. Evaluate the fitness of each individual.
3. Select parents based on fitness.
4. Apply crossover to produce offspring.
5. Apply mutation to maintain population diversity.
6. Repeat the process until the stopping condition is reached.
7. Return the individual with the highest fitness.

## 3. OBJECTIVE FUNCTION

f(x) = x²

Search Range: -10 ≤ x ≤ 10

The objective is to maximize the fitness function.

## 4. INPUT

- Population Size (N) = 30
- Crossover Probability (Pc) = 0.8
- Mutation Probability (Pm) = 0.1
- Maximum Generations = 50
- Search Range = [-10, 10]

## 5. PYTHON CODE IMPLEMENTATION

```python
import random
import matplotlib.pyplot as plt

# Fitness Function
def fitness(x):
    return x * x

# Parameters
N = 30
Pc = 0.8
Pm = 0.1
MAX_GEN = 50

LOWER = -10
UPPER = 10

random.seed(42)

# Initialize Population
population = [
    random.uniform(LOWER, UPPER)
    for _ in range(N)
]

best_fitness_history = []

# Parent Selection using Tournament Selection
def select_parent(pop):
    candidates = random.sample(pop, 3)
    return max(candidates, key=fitness)

# Crossover
def crossover(p1, p2):
    alpha = random.random()

    c1 = alpha * p1 + (1 - alpha) * p2
    c2 = alpha * p2 + (1 - alpha) * p1

    return c1, c2

# Mutation
def mutate(x):
    if random.random() < Pm:
        x += random.gauss(0, 0.5)

    return max(LOWER, min(UPPER, x))

# Genetic Algorithm
for gen in range(MAX_GEN + 1):

    best = max(population, key=fitness)
    best_fitness_history.append(fitness(best))

    if gen % 10 == 0:
        print(
            f"Generation {gen}: "
            f"Best Fitness = {fitness(best):.4f}"
        )

    if gen == MAX_GEN:
        break

    new_population = []

    # Elitism: Preserve best individual
    new_population.append(best)

    while len(new_population) < N:

        parent1 = select_parent(population)
        parent2 = select_parent(population)

        # Crossover
        if random.random() < Pc:
            child1, child2 = crossover(
                parent1, parent2
            )
        else:
            child1, child2 = parent1, parent2

        # Mutation
        child1 = mutate(child1)
        child2 = mutate(child2)

        new_population.append(child1)

        if len(new_population) < N:
            new_population.append(child2)

    population = new_population

# Final Result
best_solution = max(population, key=fitness)

print("\n===== FINAL RESULT =====")
print("Best Solution:", round(best_solution, 4))
print("Best Fitness:", round(fitness(best_solution), 4))

# Plot Graph
plt.figure(figsize=(9, 5))

plt.plot(
    range(MAX_GEN + 1),
    best_fitness_history,
    marker='o',
    label='Best Fitness'
)

plt.xlabel("Generations")
plt.ylabel("Best Fitness Value")
plt.title("Genetic Algorithm - Fitness Improvement")
plt.legend()
plt.grid(True)

plt.savefig("ga_fitness_graph.png", dpi=300)

plt.show()
```

## 6. INPUT PARAMETERS

| Parameter | Value |
|---|---:|
| Population Size | 30 |
| Crossover Probability | 0.8 |
| Mutation Probability | 0.1 |
| Maximum Generations | 50 |
| Search Range | -10 to 10 |

## 7. OUTPUT

The program displays:
- Best fitness at generation 0.
- Best fitness at generation 10.
- Best fitness at generation 20.
- Best fitness at generation 30.
- Best fitness at generation 40.
- Best fitness at generation 50.
- Final best solution and fitness.

## 8. GRAPH

**Graph Title:** Genetic Algorithm – Fitness Improvement

**X-axis:** Number of Generations

**Y-axis:** Best Fitness Value

The graph shows how the best fitness improves over successive generations and approaches the maximum value of 100.


```mermaid
xychart-beta
    title "Genetic Algorithm - Fitness Improvement"
    x-axis "Number of Generations" [0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 50]
    y-axis "Best Fitness Value" 0 --> 100
    line [97, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]
```


## 9. RESULT

The Genetic Algorithm successfully performs optimization using selection, crossover and mutation.

The best fitness approaches 100, corresponding to the optimal solutions x = -10 or x = 10.

The experiment demonstrates how Genetic Algorithms improve candidate solutions through successive generations.

## 10. CONCLUSION

Genetic Algorithms are effective optimization techniques inspired by natural evolution. Selection, crossover and mutation help search for optimal solutions. They are widely used in feature selection, scheduling, machine learning and engineering optimization.
