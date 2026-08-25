import numpy as np

def best(fitnesses, selected_proportion, selection_strength, rng):
    num_survivors = int(fitnesses.size * (1 - selected_proportion))
    return np.argpartition(fitnesses, num_survivors)[:num_survivors]

def independent_choice(weights, rng):
    probs = weights / np.max(weights)
    random_floats = rng.random(weights.size)
    survived = random_floats < probs
    return np.where(survived)[0]

def fixed_choice(weights, selected_proportion, rng):
    num_survivors = int(weights.size * (1 - selected_proportion))
    probs = weights / np.sum(weights)
    return rng.choice(weights.size, size=num_survivors, p=probs, replace=False)

def rp(fitnesses, selected_proportion, selection_strength):
    ranks = np.argsort(np.argsort(-fitnesses))
    return ranks

def rank_probability_independent(fitnesses, selected_proportion, selection_strength, rng):
    weights = rp(fitnesses, selected_proportion, selection_strength)
    return independent_choice(weights, rng)

def rank_probability_fixed(fitnesses, selected_proportion, selection_strength, rng):
    weights = rp(fitnesses, selected_proportion, selection_strength)
    return fixed_choice(weights, selected_proportion, rng)

def sh(fitnesses: np.ndarray, selected_proportion, selection_strength):
    return -fitnesses - np.min(-fitnesses)

def sh_independent(fitnesses, selected_proportion, selection_strength, rng):
    weights = sh(fitnesses, selected_proportion, selection_strength)
    return independent_choice(weights, rng)

def sh_fixed(fitnesses, selected_proportion, selection_strength, rng):
    weights = sh(fitnesses, selected_proportion, selection_strength)
    return fixed_choice(weights, selected_proportion, rng)

def sm(fitnesses: np.ndarray, selected_proportion, selection_strength):
    shifted = -fitnesses - np.max(-fitnesses)
    if np.min(shifted) == 0:
        return fitnesses
    scaled = shifted / -np.min(shifted) * selection_strength
    return np.exp(scaled)

def softmax_independent(fitnesses: np.ndarray, selected_proportion, selection_strength, rng):
    weights = sm(fitnesses, selected_proportion, selection_strength)
    return independent_choice(weights, rng)

def softmax_fixed(fitnesses, selected_proportion, selection_strength, rng):
    weights = sm(fitnesses, selected_proportion, selection_strength)
    return fixed_choice(weights, selected_proportion, rng)