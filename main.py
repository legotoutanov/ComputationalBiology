from evolver import Evolver
import fitness_functions as f
import selection_functions as s
import numpy as np

if __name__ == "__main__":
    E = Evolver(fitness_function_name="dpolynomial1", selection_function_name="softmax_fixed",
                num_mate_choices=1, generations=750, selection_strength=9, phenotype_size=100, mutation_rate=0.001, seed=42)

    E.multi_run({"num_mate_choices": [1, 2, 3], "selection_strength": [1.5, 3]}, False)
    E.multi_graph("fitness")