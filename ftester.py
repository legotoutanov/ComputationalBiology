import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng()

POPULATION = 1000
GENOTYPE_SIZE = 1000
PHENOTYPE_SIZE = 50

phenotype_matrix = rng.normal(size=(GENOTYPE_SIZE, PHENOTYPE_SIZE))

#Fitness Functions
def rastrigin_function(phenotypes: np.ndarray) -> np.ndarray:
    A = 10
    return np.sum(phenotypes ** 2, axis=1) - A * np.sum(np.cos(2 * np.pi * phenotypes), axis=1)

fitness_direction = rng.normal(size=(PHENOTYPE_SIZE,))
def linear_function(phenotypes: np.ndarray) -> np.ndarray:
    return phenotypes @ fitness_direction
gene_goodness = phenotype_matrix @ fitness_direction

def d(phenotypes: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(phenotypes ** 2, axis=1))

def dpolynomial1(phenotypes: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.sum(phenotypes ** 2, axis=1))
    #minima at (0, 0) and (sqrt(2 + sqrt(2)), -4 - 4sqrt(2)) ~ (1.848, -9.657)
    return d ** 6 - 6 * d ** 4 + 6 * d ** 2

def dpolynomial2(phenotypes: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.sum(phenotypes ** 2, axis=1))
    #minima at (0, 0), (1, 4), (2, -4)
    return 12 * d ** 7 - 36 * d ** 6 - 57 * d ** 5 + 315 * d ** 4 - 383 * d ** 3 + 153 * d ** 2

def p0(phenotypes: np.ndarray) -> np.ndarray:
    return phenotypes[:,0]

fitness_function = p0

genotypes = rng.integers(0, 2, (POPULATION, GENOTYPE_SIZE), np.bool)
phenotypes = genotypes @ phenotype_matrix

fitnesses = fitness_function(phenotypes)
plt.hist(fitnesses, 30)
plt.show()