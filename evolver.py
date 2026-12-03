import itertools
import colorsys

import numpy as np
import matplotlib.pyplot as plt
import fitness_functions
import selection_functions
from pathos.pools import ProcessPool

#Testing Change

GENERATION_VARIABLES = 'fitness, fitness range, genotype spread, genotype spread range, alignment, d, d range, preference d, preference d range, phenotype 0, phenotype 0 range, alignment angle, num good genes, fitness decrease 5'
FINAL_VARIABLES = 'fitness, genotype spread, alignment, d, preference d, phenotype 0, alignment angle, num good genes, max fitness decrease'


class Evolver:

    def __init__(self, population=1000, genotype_size=1000, phenotype_size=50,
                 mutation_rate=0.001, num_mate_choices=1,selection_strength=1,
                 selected_proportion=0.5, generations=1000, fitness_function=None, fitness_function_name="linear",
                 selection_function=None, selection_function_name="best", seed=None, generate_new_seed=False):
        if seed is None:
            self.seed = np.random.randint(0, 2**31)
        elif generate_new_seed:
            temp_rng = np.random.default_rng(seed)
            self.seed = temp_rng.integers(0, 2**31)
        else:
            self.seed = seed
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
                self.fitness_function = getattr(fitness_functions, fitness_function_name)
        self.selection_function = selection_function
        self.selection_function_name = selection_function_name
        if selection_function is None:
            self.selection_function = getattr(selection_functions, selection_function_name)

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

            frame['fitness'] = np.mean(fitnesses)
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

            if gen >= 5:
                frame['fitness_decrease_5'] = self.history[gen-5]['fitness'] - frame['fitness']

            if gen == self.generations - 1 and gen >= 5:
                frame['max_fitness_decrease'] = np.max([h['fitness_decrease_5'] for h in self.history[5:] + [frame]])

            self.history.append(frame)

        return np.mean(phenotypes, axis=0)

    def multi_run(self, param_dict, new_seed=True):
        """
        param_dict: dictionary where keys are variable names (e.g. "population", "mutation_rate")
                    and values are lists/arrays of values for each variable.
        Runs on every combination of variables and sets self.multi_history to an ndarray of len(param_dict) dimensions.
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

        arr = np.empty(len(results), dtype=object)
        arr[:] = results
        self.multi_history = arr.reshape(shape)

    def get_history(self, metric):
        return [frame.get(metric) for frame in self.history]

    def get_multi_history(self, metric):
        extract = np.vectorize(lambda history: [frame.get(metric) for frame in history], otypes=[object])
        return extract(self.multi_history)

    def get_final_history(self, metric):
        extract = np.vectorize(lambda history: history[-1].get(metric), otypes=[object])
        return extract(self.multi_history)

    def create_title(self, vars=None):
        temps = []
        if vars is not None:
            for var in vars:
                temps.append(getattr(self, var))
                setattr(self, var, "changing")
        title =  (f"Pop: {self.population}, GSize: {self.genotype_size}, PSize: {self.phenotype_size}\n"
                  f"MutRate: {self.mutation_rate}, MateChoices: {self.num_mate_choices}, SStrength: {self.selection_strength}, SProp: {self.selected_proportion} \n"
                  f"Gens: {self.generations}, FitFunc: {self.fitness_function_name}, SelectFunc: {self.selection_function_name}")
        if vars is not None:
            for var, temp in zip(vars, temps):
                setattr(self, var, temp)
        return title

    def convert_key(self, key):
        return key.replace(" ", "_")

    def graph(self, metric):
        """
        metric can be one of {generation_variables} or a list of metrics
        """
        if isinstance(metric, str):
            metrics = [metric]
        else:
            metrics = metric

        for m in metrics:
            self.add_metric_to_plot(plt, m)

        if len(metrics) > 1:
            plt.legend(metrics)
        plt.title(self.create_title())
        plt.xlabel("Generation")
        plt.ylabel(metric)
        plt.show()

    def add_metric_to_plot(self, plot, metric, color=None):
        key = self.convert_key(metric)
        if key.endswith('_range'):
            plot.fill_between(range(len(self.history)), self.get_history(f"min_{key[:-6]}"), self.get_history(f"max_{key[:-6]}"), color=color, alpha=0.3)
        else:
            plot.plot(range(len(self.history)), self.get_history(key), color=color, linewidth=2)

    def two_axis_graph(self, metric1, metric2):
        """
        metrics can be from {generation_variables}
        """
        fig, ax1 = plt.subplots()
        
        color1 = 'tab:red'
        self.add_metric_to_plot(ax1, metric1, color1)
        ax1.set_ylabel(metric1, color=color1)
        ax1.tick_params(axis='y', labelcolor=color1)

        ax2 = ax1.twinx()
        color2 = 'tab:blue'
        self.add_metric_to_plot(ax2, metric2, color2)
        ax2.set_ylabel(metric2, color=color2)
        ax2.tick_params(axis='y', labelcolor=color2)

        plt.xlabel('Generation')
        plt.title(self.create_title())
        plt.show()

    def multi_graph(self, metric, swap=False):
        """
        metric can be from {generation_variables}
        Supports 1 or 2 variables.
        When 2 variables are provided:
          - Variable 1 (or Variable 2 if swap=True) is represented by hue.
          - Variable 2 (or Variable 1 if swap=True) is represented by brightness.
          - Each line is labeled in the legend.
        """
        assert self.var_names is not None and len(self.var_names) in (1, 2), "multi_graph requires 1 or 2 variables"
        key = self.convert_key(metric)
        is_range = key.endswith('_range')

        if len(self.var_names) == 1:
            if is_range:
                base_key = key[:-6]
                min_histories = np.stack(self.get_multi_history("min_" + base_key))
                max_histories = np.stack(self.get_multi_history("max_" + base_key))
                for min_history, max_history in zip(min_histories, max_histories):
                    plt.fill_between(range(len(min_history)), min_history, max_history, alpha=0.3)
            else:
                histories = np.stack(self.get_multi_history(key))
                plt.plot(range(max([len(h) for h in histories])), histories.T, linewidth=2)
            plt.legend(self.var_values[0], title=self.var_names[0])
        else:
            hue_var_idx = 1 if swap else 0
            bright_var_idx = 0 if swap else 1
            n_hue = len(self.var_values[hue_var_idx])
            n_bright = len(self.var_values[bright_var_idx])

            if is_range:
                base_key = key[:-6]
                min_histories = self.get_multi_history(f"min_{base_key}")
                max_histories = self.get_multi_history(f"max_{base_key}")
            else:
                histories = self.get_multi_history(key)

            n1 = len(self.var_values[0])
            n2 = len(self.var_values[1])

            for i in range(n1):
                for j in range(n2):
                    hue_idx = j if swap else i
                    bright_idx = i if swap else j

                    h = hue_idx / n_hue
                    v = 0.35 + 0.60 * (bright_idx / (n_bright - 1)) if n_bright > 1 else 0.85
                    color = colorsys.hsv_to_rgb(h, 0.85, v)

                    val1 = self.var_values[0][i]
                    val2 = self.var_values[1][j]
                    label = f"{self.var_names[0]}={val1}, {self.var_names[1]}={val2}"

                    if is_range:
                        min_h = min_histories[i, j]
                        max_h = max_histories[i, j]
                        plt.fill_between(range(len(min_h)), min_h, max_h, color=color, alpha=0.3, label=label)
                    else:
                        h_data = histories[i, j]
                        plt.plot(range(len(h_data)), h_data, color=color, linewidth=2, label=label)

            plt.legend()

        plt.xlabel('Generation')
        plt.ylabel(metric)
        plt.title(self.create_title(self.var_names))
        plt.show()

    def graph_over_var(self, metric):
        """
        metric can be from {final_variables} or a list of metrics
        """
        assert self.var_names is not None and len(self.var_names) == 1

        if isinstance(metric, str):
            metrics = [metric]
        else:
            metrics = metric

        for m in metrics:
            self.add_final_metric_to_plot(plt, m)

        if len(metrics) > 1:
            plt.legend(metrics)
        plt.xlabel(self.var_names[0])
        plt.ylabel(metric)
        plt.title(self.create_title(self.var_names))
        plt.show()

    def add_final_metric_to_plot(self, plot, metric, color=None):
        key = self.convert_key(metric)
        history = self.get_final_history(key)
        plot.plot(self.var_values[0], history, linewidth=2, color=color)

    def two_axis_graph_over_var(self, metric1, metric2):
        """
        metrics can be from {final_variables}
        """
        assert self.var_names is not None and len(self.var_names) == 1

        fig, ax1 = plt.subplots()
        color1 = 'tab:red'
        self.add_final_metric_to_plot(ax1, metric1, color1)
        ax1.set_ylabel(metric1, color=color1)
        ax1.tick_params(axis='y', labelcolor=color1)

        ax2 = ax1.twinx()
        color2 = 'tab:blue'
        self.add_final_metric_to_plot(ax2, metric2, color2)
        ax2.set_ylabel(metric2, color=color2)
        ax2.tick_params(axis='y', labelcolor=color2)

        plt.xlabel(self.var_names[0])
        plt.title(self.create_title(self.var_names))
        plt.show()

    def multi_graph_over_var(self, metric, swap=False):
        """
        metric can be from {final_variables}
        """
        assert self.var_names is not None and len(self.var_names) == 2

        key = self.convert_key(metric)
        results = self.get_final_history(key)
        if not swap:
            results = results.T
        x_values = self.var_values[1] if swap else self.var_values[0]
        for row in results:
            plt.plot(x_values, row, linewidth=2)

        x_label = self.var_names[1] if swap else self.var_names[0]
        plt.xlabel(x_label)
        plt.ylabel(metric)
        legend_values = self.var_values[0] if swap else self.var_values[1]
        legend_title = self.var_names[0] if swap else self.var_names[1]
        plt.legend(legend_values, title=legend_title)
        plt.title(self.create_title(self.var_names))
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
        init_params['seed'],
        new_seed
    )

    copy.run()
    param_str = ", ".join(f"{var}={val}" for var, val in zip(variables, combo))
    print(f"Completed {param_str}")
    return copy.history