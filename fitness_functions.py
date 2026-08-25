import numpy as np

def rastrigin_function_creator(A, B):
    def rastrigin_function(phenotypes):
        return np.sum(phenotypes ** 2, axis=1) - A * np.sum(np.cos(B * phenotypes), axis=1)
    return rastrigin_function

def linear_function_creator(phenotype_size):
    fitness_direction = np.random.normal(size=(phenotype_size,))
    def linear_function(phenotypes):
        return phenotypes @ fitness_direction
    #gene_goodness = phenotype_matrix @ fitness_direction
    return linear_function, fitness_direction

def dpolynomial1(phenotypes):
    d = np.sqrt(np.sum(phenotypes ** 2, axis=1))
    scaler = 0.76 / 200
    d = d * scaler
    return d ** 6 - 6 * d ** 4 + 6 * d ** 2

def dpolynomial2(phenotypes):
    d = np.sqrt(np.sum(phenotypes ** 2, axis=1))
    return 12 * d ** 7 - 36 * d ** 6 - 57 * d ** 5 + 315 * d ** 4 - 383 * d ** 3 + 153 * d ** 2

def dpolynomial3(phenotypes):
    d = np.sqrt(np.sum(phenotypes ** 2, axis=1))
    scaler = 1.4 / 110
    d = d * scaler
    return (d - 2)**2 * (d - 1) * (d + 1) * (d + 2)**2

def dpolynomial_slant(phenotypes):
    return dpolynomial1(phenotypes) - phenotypes[:,0] / 800

def waves_upon_waves(phenotypes):
    amp_scaler = 2
    num_waves = 5
    base_wave_frequency = 120
    output = 0
    for i in range(num_waves):
        scale = amp_scaler ** i
        output += np.sum(-np.cos(phenotypes * 2 * np.pi * scale / base_wave_frequency) / scale, axis=1)
    return output