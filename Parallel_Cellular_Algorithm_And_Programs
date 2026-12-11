# PARALLEL CELLULAR GENETIC ALGORITHM FOR TASK SCHEDULING IN GRIDS

## 1. RESEARCH PAPER DETAILS

**Title:** A New Parallel Asynchronous Cellular Genetic Algorithm for
Scheduling in Grids

**Authors:** Frederic Pinel, Bernabe Dorronsoro, and Pascal Bouvry

**Conference:** IEEE International Symposium on Parallel and Distributed
Processing Workshops and PhD Forum

**Year:** 2010 (please confirm against the paper's first page)

**Method:** Parallel Asynchronous Cellular Genetic Algorithm (PA-CGA).

### Focus of Research

-   Cellular genetic algorithms, where each individual lives in a cell
    and interacts only with its neighbouring cells.
-   Parallel execution of the cell updates on multicore processors.
-   Asynchronous cell updates for faster convergence.
-   Scheduling independent tasks efficiently in a computational grid.

**Research paper:** A New Parallel Asynchronous Cellular Genetic
Algorithm for Scheduling in Grids (IEEE).

## 2. PROBLEM STATEMENT

A computational grid contains several machines of different speeds.
Many independent tasks must be assigned to these machines. A poor
assignment overloads some machines while others sit idle.

A cellular genetic algorithm places one candidate schedule in each cell
of a grid. Each cell communicates only with its neighbours, which keeps
the population diverse and makes the algorithm easy to run in parallel.

The objective is to implement a Parallel Cellular Genetic Algorithm to
schedule independent tasks on grid machines and minimize the makespan.

The algorithm aims to:

1.  Define the number of cells and the maximum number of iterations.
2.  Initialize all cells with random schedules.
3.  For each cell (in parallel), read its state and identify its
    neighbouring cells.
4.  Receive information from the neighbours.
5.  Perform crossover and mutation to generate an offspring.
6.  Replace the current individual if the offspring is better.
7.  Synchronize all cells and update the states of all cells.
8.  Check the termination condition and repeat.
9.  Display the final cell states and the best schedule.

## 3. OBJECTIVE

Assign each of n independent tasks to one of m machines so that the
**makespan** is minimized.

-   The load of a machine is the sum of the execution times of the tasks
    assigned to it.
-   The makespan is the largest machine load, that is, the time at which
    the last machine finishes.

Makespan = max over machines j of (sum of ETC[t][j] for tasks t on j)

ETC[t][j] is the expected time to compute task t on machine j.

## 4. INPUT PARAMETERS

  Parameter                          Value
  -------------------------------- -------
  Number of tasks                       32
  Number of machines                     4
  Grid of cells                        5x5
  Number of cells                       25
  Neighbourhood                  L5 (4 neighbours, toroidal)
  Maximum iterations                   100
  Crossover probability                0.9
  Mutation probability (per gene)     0.05
  Random seed                           42

### Machine Speeds

  Machine   Relative speed
  -------- ----------------
  0                     1.0
  1                     1.5
  2                     2.0
  3                     2.5

### Task Sizes

Task sizes are generated with seed 42 as random integers from 10 to 99.
The execution time is ETC[t][m] = size[t] / speed[m].

``` text
[61, 24, 81, 70, 30, 92, 96, 84, 84, 97, 33, 12, 31, 62, 11, 97,
 39, 47, 11, 73, 69, 30, 42, 85, 67, 31, 98, 58, 68, 51, 69, 89]
```

The sizes sum to 1892.

## 5. PYTHON CODE IMPLEMENTATION

Save the program as `cellular_ga.py`.

``` python
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42)

# ---------------- Problem: independent task scheduling in a grid ----------------
num_tasks = 32
num_machines = 4

# ETC matrix: ETC[t][m] = execution time of task t on machine m
task_size = np.random.randint(10, 100, size=num_tasks)
machine_speed = np.array([1.0, 1.5, 2.0, 2.5])
ETC = np.round(task_size[:, None] / machine_speed[None, :], 2)

# ---------------- Cellular GA parameters ----------------
grid_rows, grid_cols = 5, 5          # number of cells = 25
num_cells = grid_rows * grid_cols
max_iterations = 100
crossover_prob = 0.9
mutation_prob = 0.05

# Makespan = completion time of the busiest machine
def makespan(chromosome):
    loads = np.zeros(num_machines)
    for task, machine in enumerate(chromosome):
        loads[machine] += ETC[task][machine]
    return loads.max()

# Neighbouring cells (L5 neighbourhood on a toroidal grid)
def neighbours(cell):
    r, c = divmod(cell, grid_cols)
    return [
        ((r - 1) % grid_rows) * grid_cols + c,
        ((r + 1) % grid_rows) * grid_cols + c,
        r * grid_cols + (c - 1) % grid_cols,
        r * grid_cols + (c + 1) % grid_cols,
    ]

# Initialize all cells with random values (assign initial state)
cells = np.random.randint(0, num_machines, size=(num_cells, num_tasks))
fitness = np.array([makespan(ch) for ch in cells])

best_history = []
mean_history = []

for iteration in range(1, max_iterations + 1):

    new_cells = cells.copy()
    new_fitness = fitness.copy()

    # Every cell is updated "in parallel": all cells read the OLD
    # population and write to the NEW one (synchronous update)
    for cell in range(num_cells):

        # Read current cell state and identify neighbouring cells
        neigh = neighbours(cell)

        # Receive information from neighbours (binary tournament)
        a, b = np.random.choice(neigh, 2, replace=False)
        mate = a if fitness[a] < fitness[b] else b

        # Crossover (two-point) -> offspring
        child = cells[cell].copy()
        if np.random.rand() < crossover_prob:
            p1, p2 = sorted(np.random.choice(num_tasks, 2, replace=False))
            child[p1:p2] = cells[mate][p1:p2]

        # Mutation
        for t in range(num_tasks):
            if np.random.rand() < mutation_prob:
                child[t] = np.random.randint(num_machines)

        # Replace current individual if offspring is better
        child_fit = makespan(child)
        if child_fit < fitness[cell]:
            new_cells[cell] = child
            new_fitness[cell] = child_fit

    # Synchronize all cells and update the states of all cells
    cells, fitness = new_cells, new_fitness

    best_history.append(fitness.min())
    mean_history.append(fitness.mean())

    if iteration == 1 or iteration % 20 == 0:
        print(f"Iteration {iteration}: Best Makespan = {fitness.min():.4f}")

best_cell = int(np.argmin(fitness))
print("\n========== FINAL RESULT ==========")
print("Best Schedule (task -> machine):", cells[best_cell].tolist())
print("Best Makespan:", round(fitness[best_cell], 4))

loads = np.zeros(num_machines)
for t, m in enumerate(cells[best_cell]):
    loads[m] += ETC[t][m]
print("Machine Loads:", np.round(loads, 2).tolist())

lower_bound = task_size.sum() / machine_speed.sum()
print("Ideal lower bound (perfect balance):", round(lower_bound, 4))

plt.figure(figsize=(9, 5))
plt.plot(range(1, max_iterations + 1), best_history, label="Best Makespan")
plt.plot(range(1, max_iterations + 1), mean_history, "--", label="Mean Makespan")
plt.xlabel("Iterations")
plt.ylabel("Makespan")
plt.title("Parallel Cellular Genetic Algorithm - Grid Scheduling")
plt.legend()
plt.grid(True)
plt.savefig("cga_convergence_graph.png", dpi=300)
print("\nGraph saved as cga_convergence_graph.png")
```

## 6. ALGORITHM PARAMETERS

  -----------------------------------------------------------------------
  Parameter                           Description
  ----------------------------------- -----------------------------------
  Number of cells                     Size of the population. Each cell
                                      holds one candidate schedule.

  Maximum iterations                  Number of generations the cells are
                                      updated.

  Neighbourhood                       The cells a cell can exchange
                                      information with (here the four
                                      cells north, south, east and west,
                                      wrapping at the edges).

  Chromosome                          A list with one entry per task. The
                                      entry is the machine the task runs
                                      on.

  Crossover probability               Chance that an offspring takes a
                                      segment from a neighbour.

  Mutation probability                Chance that a task is moved to a
                                      random machine.

  Makespan (fitness)                  Finish time of the busiest machine.
                                      Lower is better.
  -----------------------------------------------------------------------

### Working Principle

1.  **Initialization:** Define the number of cells and the maximum
    iterations. Fill every cell with a random schedule and assign its
    initial state.
2.  **Read state and neighbours:** For each cell, read its current
    schedule and identify its neighbouring cells.
3.  **Receive information:** The cell picks a mate from its neighbours
    using a binary tournament.
4.  **Crossover and mutation:** The cell combines part of its own
    schedule with the mate's schedule, then randomly mutates a few
    tasks to generate an offspring.
5.  **Replacement:** The offspring replaces the current individual only
    if its makespan is better.
6.  **Synchronization:** All cells are updated together, so every cell
    reads the previous generation and writes the next one.
7.  **Termination:** Repeat until the maximum number of iterations, then
    display the final cell states and the best schedule.

**Synchronous vs. asynchronous:** The paper's PA-CGA updates cells
asynchronously, meaning a cell can use neighbours already updated in
the current iteration. The pseudocode in these notes synchronizes all
cells at the end of every iteration, and this program follows the
notes. The cell updates are independent within an iteration, so they
could run on separate cores. This program runs them one after another to
keep it simple.

## 7. EXPECTED OUTPUT

The output below was produced by running the program above with random
seed 42.

``` text
Iteration 1: Best Makespan = 317.0000
Iteration 20: Best Makespan = 276.8000
Iteration 40: Best Makespan = 274.6700
Iteration 60: Best Makespan = 272.6700
Iteration 80: Best Makespan = 272.6700
Iteration 100: Best Makespan = 272.5000

========== FINAL RESULT ==========
Best Schedule (task -> machine): [2, 1, 2, 1, 1, 3, 2, 3, 1, 3, 3, 1, 1, 2, 1, 2, 0, 0, 2, 3, 0, 3, 1, 3, 3, 3, 1, 0, 2, 0, 2, 3]
Best Makespan: 272.5
Machine Loads: [264.0, 268.0, 272.5, 272.4]
Ideal lower bound (perfect balance): 270.2857

Graph saved as cga_convergence_graph.png
```

**Note:** These values are from one run with seed 42. Other seeds give
different numbers, though the same downward trend.

## 8. GRAPH

**Graph Title:** Parallel Cellular Genetic Algorithm - Grid Scheduling

**X-axis:** Number of Iterations

**Y-axis:** Makespan

The graph (`cga_convergence_graph.png`) shows the best makespan and the
mean makespan of all cells at each iteration.

-   The best makespan falls quickly in the first iterations and then
    flattens.
-   The mean makespan approaches the best makespan as good schedules
    spread from cell to cell through the neighbourhoods.
-   The best makespan never rises, because a cell only accepts an
    offspring that is better.

The following uses the measured values from the run above.

``` mermaid
xychart-beta
    title "PA-CGA - Measured Best Makespan"
    x-axis "Iterations" [1, 20, 40, 60, 80, 100]
    y-axis "Best Makespan" 260 --> 330
    line [317, 276.8, 274.67, 272.67, 272.67, 272.5]
```

## 9. RESULT

The cellular genetic algorithm reduced the makespan from 317.0 after the
first iteration to 272.5 after 100 iterations. The machine loads ended
at 264.0, 268.0, 272.5 and 272.4. The ideal makespan, if the work could
be split perfectly across the machines, is 270.29, so the schedule found
is within about 0.8% of that bound.

## 10. CONCLUSION

A cellular genetic algorithm keeps one candidate solution per cell and
lets each cell interact only with its neighbours. Good schedules spread
slowly across the grid, which preserves diversity and helps avoid early
convergence on a poor solution. Because each cell's update depends only
on a few neighbours, the updates map naturally onto multicore
processors, which is the motivation for the parallel asynchronous
version in the paper. The approach suits grid scheduling and other
combinatorial optimization problems.

**Important:** This is an educational implementation of a cellular
genetic algorithm that follows the pseudocode in the notes, using a
small synthetic scheduling problem. It is not a reproduction of the
paper's PA-CGA experiments. The paper uses standard benchmark instances,
and its asynchronous update and multithreaded implementation are not
reproduced here.

