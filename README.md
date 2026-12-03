# Sexual Selection Population Simulator

A Python simulation tool for modeling the evolution of a population under sexual selection.

## Overview

A population is set up by creating an instance of the `Evolver` class. Once initialized, simulations can be executed using single runs (`run()`) or parameter sweeps (`multi_run()`), with several built-in graphing methods available to visualize the evolutionary outcomes.

## Quickstart Example

The example below initializes an `Evolver` instance, runs a multi-parameter sweep across different mate choice counts and selection strengths, and plots the resulting fitness trajectories:

```python
from evolver import Evolver  # Adjust import to match your module/file name

# 1. Initialize the population and evolutionary parameters
E = Evolver(
    fitness_function_name="dpolynomial1",
    selection_function_name="softmax_fixed",
    num_mate_choices=1,
    generations=750,
    selection_strength=9,
    phenotype_size=100,
    mutation_rate=0.001,
    seed=42
)

# 2. Run a parameter sweep across mate choices and selection strengths
E.multi_run({"num_mate_choices": [1, 2, 3], "selection_strength": [1.5, 3]}, False)

# 3. Visualize the fitness results
E.multi_graph("fitness")
```

![Resulting graph from the run](assets/fitness_graph.png)