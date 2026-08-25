from evolver import Evolver
import fitness_functions as f
import selection_functions as s
import numpy as np

if __name__ == "__main__":
    E = Evolver(fitness_function=f.dpolynomial1, fitness_function_name="dpolynomial1",
                selection_function=s.softmax_fixed, selection_function_name="softmax_fixed",
                num_mate_choices=1, generations=500, selection_strength=3, phenotype_size=50, mutation_rate=0.001)

    E.run()
    E.graph(["fitness", "fitness range", "d", "d range", "alignment"])