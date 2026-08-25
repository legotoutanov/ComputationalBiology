import itertools

import numpy as np
import matplotlib.pyplot as plt
import fitness_functions
import selection_functions
from pathos.pools import ProcessPool

#Testing Change

class Evolver:

    def __init__(self, population=1000, genotype_size=1000, phenotype_size=50,
                 mutation_rate=0.001, num_mate_choices=1,selection_strength=1,
                 selected_proportion=0.5, generations=1000, fitness_function=None, fitness_function_name="linear",
                 selection_function=None, selection_function_name="best", seed=None):
        self.seed = seed
        if seed is None:
            self.seed = np.random.randint(2 ** 31)
        self.rng = np.random.default_rng(self.seed)
        self.population = population
        self.genotype_size = genotype_size
        self.phenotype_size = phenotype_size
        self.mutation_rate = mutation_rate
        self.num_mate_choices = num_mate_choices
        self.selection_strength = selection_strength
        self.selected_proportion = selected_proportion
        self.generations = generations
        self.fitness_function = fitness_function
        self.fitness_function_name = fitness_function_name
        self.fitness_direction = None
        if fitness_function is None:
            if fitness_function_name == "linear":
                self.fitness_function, self.fitness_direction = fitness_functions.linear_function_creator(phenotype_size)
            elif fitness_function_name.startswith("rastrigin"):
                #name will be in the form rastrigin(A, B)
                comma_index = fitness_function_name.index(",")
                self.fitness_function = fitness_functions.rastrigin_function_creator(float(fitness_function_name[10:comma_index]), float(fitness_function_name[comma_index+2:-1]))
            else:
                self.fitness_function = eval(f"fitness_functions.{fitness_function_name}")
        self.selection_function = selection_function
        self.selection_function_name = selection_function_name
        if selection_function is None:
            self.selection_function = eval(f"selection_functions.{selection_function_name}")

        self.history = []
        self.multi_history = np.ndarray(shape=(0,))

        self.var_names = None
        self.var_values = []

    def produce_offspring(self, genome1, genome2):
        average_genome = (genome1.astype(np.int8) + genome2.astype(np.int8)) / 2
        p = average_genome * (1 - 2 * self.mutation_rate) + self.mutation_rate
        return self.rng.binomial(1, p=p)

    def run(self):
        phenotype_matrix = self.rng.normal(size=(self.genotype_size, self.phenotype_size))
        preference_matrix = self.rng.normal(size=(self.genotype_size, self.phenotype_size))

        gene_goodness = None
        if self.fitness_direction is not None:
            gene_goodness = phenotype_matrix @ self.fitness_direction

        starting_genotype = self.rng.integers(0, 2, self.genotype_size, np.bool)
        genotypes = np.tile(starting_genotype, (self.population, 1))

        for gen in range(self.generations):

            phenotypes = genotypes @ phenotype_matrix

            #DEATH
            fitnesses = self.fitness_function(phenotypes)

            survivor_indices = self.selection_function(fitnesses, self.selected_proportion, self.selection_strength, self.rng)
            survivors = len(survivor_indices)

            num_surviving_females = survivors // 2
            num_surviving_males = survivors - num_surviving_females

            surviving_female_genotypes = genotypes[survivor_indices[:num_surviving_females]] #first half are female
            surviving_female_preferences = surviving_female_genotypes @ preference_matrix

            surviving_male_genotypes = genotypes[survivor_indices[num_surviving_females:]]
            surviving_male_phenotypes = phenotypes[survivor_indices[num_surviving_females:]]

            mate_pairs = []

            for i in range(self.population):
                female_index = i % num_surviving_females

                female_preference = surviving_female_preferences[female_index]

                suitor_indices = self.rng.choice(num_surviving_males, self.num_mate_choices, replace=False)

                suitor_phenotypes = surviving_male_phenotypes[suitor_indices]
                preferences = female_preference @ suitor_phenotypes.T
                mate_index = suitor_indices[np.argmax(preferences)]

                mate_pairs.append((female_index, int(mate_index)))

            next_generation = []

            for pair in mate_pairs:
                next_generation.append(self.produce_offspring(surviving_female_genotypes[pair[0]], surviving_male_genotypes[pair[1]]))

            genotypes = np.stack(next_generation)

            frame = {}
            frame['gen'] = gen

            frame['avg_fitness'] = np.mean(fitnesses)
            frame['min_fitness'] = np.min(fitnesses)
            frame['max_fitness'] = np.max(fitnesses)

            mean_genotype = np.mean(genotypes, axis=0)
            genotype_spread = mean_genotype * (1 - mean_genotype)
            frame['genotype_spread'] = np.mean(genotype_spread)
            frame['min_genotype_spread'] = np.min(genotype_spread)
            frame['max_genotype_spread'] = np.max(genotype_spread)

            avg_female_preference = np.mean(surviving_female_preferences, axis=0)
            avg_male_phenotype = np.mean(surviving_male_phenotypes, axis=0)
            male_female_alignment = np.dot(avg_male_phenotype, avg_female_preference)
            frame['alignment'] = male_female_alignment

            d = np.sqrt(np.sum(phenotypes ** 2, axis=1))
            frame['d'] = np.mean(d)
            frame['min_d'] = np.min(d)
            frame['max_d'] = np.max(d)

            preference_ds = np.sqrt(np.sum(surviving_female_preferences ** 2, axis=1))
            frame['preference_d'] = np.mean(preference_ds)
            frame['min_preference_d'] = np.min(preference_ds)
            frame['max_preference_d'] = np.max(preference_ds)

            phenotypes0 = phenotypes[:, 0]
            frame['phenotype_0'] = np.mean(phenotypes0)
            frame['min_phenotype_0'] = np.min(phenotypes0)
            frame['max_phenotype_0'] = np.max(phenotypes0)

            alignment_angle = male_female_alignment / np.sqrt(np.sum(avg_female_preference ** 2) * np.sum(avg_male_phenotype ** 2))
            frame['alignment_angle'] = alignment_angle

            if gene_goodness is not None:
                actual = np.mean(genotypes, axis=0) > 0.5
                best = gene_goodness > 0
                num_good_genes = np.sum(np.logical_xor(actual, best))
                frame['num_good_genes'] = num_good_genes

            self.history.append(frame)

    def multi_run(self, param_dict, new_seed=True):
        """
        param_dict: dictionary where keys are variable names (e.g. "population", "mutation_rate")
                    and values are lists/arrays of values for each variable.
        Runs on every combination of variables and returns an ndarray of len(param_dict) dimensions.
        """
        variables = list(param_dict.keys())
        raw_values = [list(v) for v in param_dict.values()]

        values = []
        var_values = []
        for var, val_list in zip(variables, raw_values):
            if var == "fitness_function" or var == "selection_function":
                formatted = [
                    v if isinstance(v, (list, tuple, np.ndarray)) else [v, None]
                    for v in val_list
                ]
                values.append(formatted)
                var_values.append([v[0] for v in formatted])
            else:
                values.append(val_list)
                var_values.append(val_list)

        self.var_names = variables
        self.var_values = var_values

        params = {
            'population': self.population,
            'genotype_size': self.genotype_size,
            'phenotype_size': self.phenotype_size,
            'mutation_rate': self.mutation_rate,
            'num_mate_choices': self.num_mate_choices,
            'selection_strength': self.selection_strength,
            'selected_proportion': self.selected_proportion,
            'generations': self.generations,
            'fitness_function': self.fitness_function,
            'fitness_function_name': self.fitness_function_name,
            'selection_function': self.selection_function,
            'selection_function_name': self.selection_function_name,
            'seed': self.seed,
        }

        combos = list(itertools.product(*values))
        shape = tuple(len(v) for v in values)

        pool = ProcessPool()

        try:
            results = pool.map(
                run_on_copy,
                itertools.repeat(params),
                itertools.repeat(new_seed),
                itertools.repeat(variables),
                combos,
            )
        finally:
            pool.close()
            pool.join()
            pool.clear()

        self.multi_history = np.array(results, dtype=object).reshape(shape)

    def get_history(self, metric):
        return [frame.get(metric) for frame in self.history]

    def get_multi_history(self, metric):
        extract = np.vectorize(lambda history: [frame.get(metric) for frame in history], otypes=[object])
        return extract(self.multi_history)

    def get_final_history(self, metric):
        extract = np.vectorize(lambda history: history[-1].get(metric), otypes=[object])
        return extract(self.multi_history)

    def graph_to_axis(self, ax, metric, values_or_mins, maxes=None, color):
        ax.set_ylabel(metric, color=color)
        if maxes is None or None in maxes:
            ax.plot(self.get_history('gen'), values_or_mins, color=color, linewidth=2)
        else:
            ax.fill_between(self.get_history('gen'), values_or_mins, maxes, color=color, alpha=0.3)
        # for value_or_min, max in zip(values_or_mins, maxes):
        #     if max is None:
        #         ax.plot(self.get_history('gen'), value_or_min, color=color, linewidth=2)
        #     else:
        #         ax.fill_between(self.generation_history, value_or_min, max, color=color, alpha=0.3)
        ax.tick_params(axis='y', labelcolor=color)

    def graph(self, metric):
        """
        metric can be fitness, fitness range, alignment, genotype spread, genotype spread range, num good genes, d, d range, preference d, preference d range, phenotype 0
        """
        if isinstance(metric, str):
            metrics = [metric]
        else:
            metrics = metric

        for m in metrics:
            if m.endswith(' range'):
                plt.fill_between(self.get_history("gen"), self.get_history(f"min_{m[:-6]}"), self.get_history(f"max_{m[:-6]}"), alpha=0.3)
            else:
                plt.plot(self.get_history("gen"), self.get_history(m), linewidth=2)
        plt.legend(metrics)
        plt.title(self.create_title())
        plt.show()

    def two_axis_graph(self, metric1, metric2):
        """
        metric can be fitness, fitness range, alignment, genotype spread, genotype spread range, num good genes, d, d range, preference d, preference d range, phenotype 0
        """
        fig, ax1 = plt.subplots()
        ax1.set_xlabel('Generation')

        m1a, m1b = self.get_history(metric1)
        color1 = 'tab:red'
        self.graph_to_axis(ax1, metric1, m1a, m1b, color1)

        m2a, m2b = self.get_history(metric2)
        ax2 = ax1.twinx()
        color2 = 'tab:blue'
        self.graph_to_axis(ax2, metric2, m2a, m2b, color2)

        plt.title(self.create_title())
        plt.show()

    def create_title(self, var=None):
        temp = None
        if var is not None:
            temp = getattr(self, var)
            setattr(self, var, "changing")
        title =  (f"Pop: {self.population}, GSize: {self.genotype_size}, PSize: {self.phenotype_size}\n"
                  f"MutRate: {self.mutation_rate}, MateChoices: {self.num_mate_choices}, SStrength: {self.selection_strength}, SProp: {self.selected_proportion} \n"
                  f"Gens: {self.generations}, FitFunc: {self.fitness_function_name}, SelectFunc: {self.selection_function_name}")
        if var is not None:
            setattr(self, var, temp)
        return title

    def multi_graph(self, metric):
        """
        metric can be fitness, alignment, genotype spread, num good genes, d, preference d, phenotype 0
        """
        plt.xlabel('Generation')
        history = self.get_multi_history(metric)
        plt.plot(self.generation_history, np.array(history).T, linewidth=2)
        plt.legend(self.var_values)
        plt.title(self.create_title())
        plt.show()

    def graph_over_var(self, metric1, metric2=None):
        """
        metric can be fitness, alignment, genotype spread, num good genes, d, preference d, phenotype 0
        """
        fig, ax1 = plt.subplots()
        histories1 = self.get_final_history(metric1)
        ax1.set_xlabel(self.var_name)
        color1 = 'tab:red'
        ax1.set_ylabel(metric1, color=color1)
        ax1.plot(self.var_values, np.array(histories1).T, linewidth=2, color=color1)
        ax1.tick_params(axis='y', labelcolor=color1)
        if metric2 is not None:
            histories2 = self.get_final_history(metric2)
            ax2 = ax1.twinx()
            color2 = 'tab:blue'
            ax2.set_ylabel(metric2, color=color2)
            ax2.plot(self.var_values, np.array(histories2).T, linewidth=2, color=color2)
            ax2.tick_params(axis='y', labelcolor=color2)
        plt.title(self.create_title())
        plt.show()

def run_on_copy(init_params, new_seed, variables, combo):

    for var, val in zip(variables, combo):
        if var == "fitness_function":
            init_params['fitness_function_name'] = val[0]
            init_params['fitness_function'] = val[1]
        elif var == "selection_function":
            init_params['selection_function_name'] = val[0]
            init_params['selection_function'] = val[1]
        else:
            init_params[var] = val

    copy = Evolver(
        init_params['population'],
        init_params['genotype_size'],
        init_params['phenotype_size'],
        init_params['mutation_rate'],
        init_params['num_mate_choices'],
        init_params['selection_strength'],
        init_params['selected_proportion'],
        init_params['generations'],
        init_params['fitness_function'],
        init_params['fitness_function_name'],
        init_params['selection_function'],
        init_params['selection_function_name'],
        None if new_seed else init_params['seed']
    )

    copy.run()
    param_str = ", ".join(f"{var}={val}" for var, val in zip(variables, combo))
    print(f"Completed {param_str}")
    return copy.history