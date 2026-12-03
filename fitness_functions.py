import numpy as np
import torch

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
    scaler = 0.76 / 227 #200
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

def extract_weights(phenotypes: np.ndarray, input_dim: int, output_dim: int, device: torch.device = torch.device("cpu")):
    """
    Extracts and reshapes weights and biases from phenotypes for a 1-hidden-layer MLP.
    Supports both 1D (single phenotype) and 2D (batched phenotypes) arrays.
    """
    phenotypes_2d = np.atleast_2d(phenotypes)
    n_organisms, n_phenotypes = phenotypes_2d.shape
    
    coef = input_dim + output_dim + 1
    H = max(1, (n_phenotypes - output_dim) // coef)
    num_weights_needed = H * coef + output_dim
    
    pheno_subset = phenotypes_2d[:, :num_weights_needed]
    scaled_phenotypes = pheno_subset / 30.0
    
    W = torch.tensor(scaled_phenotypes, dtype=torch.float32, device=device)
    
    w1_end = input_dim * H
    b1_end = w1_end + H
    w2_end = b1_end + output_dim * H
    b2_end = w2_end + output_dim
    
    w_fc1 = W[:, :w1_end].reshape(n_organisms, H, input_dim)
    b_fc1 = W[:, w1_end:b1_end].reshape(n_organisms, 1, H)
    w_out = W[:, b1_end:w2_end].reshape(n_organisms, output_dim, H)
    b_out = W[:, w2_end:b2_end].reshape(n_organisms, 1, output_dim)
    
    return w_fc1, b_fc1, w_out, b_out, H


def forward_pass(phenotypes: np.ndarray, input_dim: int, output_dim: int, X, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """
    Performs a batched forward pass for the given phenotypes on input data X.
    Returns tensor of shape (n_organisms, n_samples, output_dim).
    """
    w_fc1, b_fc1, w_out, b_out, _ = extract_weights(phenotypes, input_dim, output_dim, device=device)
    
    X_tensor = torch.as_tensor(X, dtype=torch.float32, device=device)
    if X_tensor.ndim == 2:
        X_batched = X_tensor.unsqueeze(0)
    else:
        X_batched = X_tensor
        
    hidden = torch.relu(torch.matmul(X_batched, w_fc1.transpose(1, 2)) + b_fc1)
    output = torch.sigmoid(torch.matmul(hidden, w_out.transpose(1, 2)) + b_out)
    return output


def generate_circle_data(n_samples: int = 200, seed: int | None = None):
    """
    Generates synthetic 2D circle classification data.
    Center is (0.0, 0.0), radius is 0.6.
    Returns:
        X: Tensor of shape (n_samples, 2)
        Y: Tensor of shape (n_samples, 1)
    """
    if seed is not None:
        torch.manual_seed(seed)
    input_dim = 2
    X = torch.rand(n_samples, input_dim) * 2 - 1
    Y = (((X[:, 0]) ** 2 + X[:, 1] ** 2) < 0.6 ** 2).float().unsqueeze(1)
    return X, Y


def nn(phenotypes: np.ndarray, input_dim: int, output_dim: int, X_raw, Y_raw) -> np.ndarray:
    """
    Takes a 2D numpy array of shape (n_organisms, n_phenotypes) containing phenotypes,
    dynamically sizes a neural network based on the phenotype length, and evaluates 
    the fitness (BCE loss) for all organisms simultaneously using a fully vectorized 
    batched forward pass. Lower fitness is better.
    """
    device = torch.device("cpu")
    Y = torch.as_tensor(Y_raw, dtype=torch.float32, device=device)
    if Y.ndim == 2:
        Y = Y.unsqueeze(0)
        
    output = forward_pass(phenotypes, input_dim, output_dim, X_raw, device=device)
    
    # Batched Binary Cross Entropy Loss calculation
    eps = 1e-7
    bce = - (Y * torch.log(output + eps) + (1 - Y) * torch.log(1 - output + eps))
    
    # Average loss per organism across dataset samples and output dimension
    fitness_scores = bce.mean(dim=(1, 2)).cpu().numpy()
    return fitness_scores


def nn_circle(phenotypes: np.ndarray) -> np.ndarray:
    """
    Circle classification task fitness function.
    """
    input_dim = 2
    output_dim = 1
    X_raw, Y_raw = generate_circle_data(n_samples=200, seed=42)
    return nn(phenotypes, input_dim, output_dim, X_raw, Y_raw)


def test_nn(phenotype: np.ndarray, input_dim: int | None = None, output_dim: int | None = None, X_test=None, Y_true=None):
    """
    Takes a single organism's phenotype, runs a forward pass on X_test, 
    and prints the coordinates, the correct target value, and the network's prediction.
    Supports either:
        test_nn(phenotype, input_dim, output_dim, X_test, Y_true)
    or:
        test_nn(phenotype, X_test, Y_true) (with dimensions inferred from X_test, Y_true)
    """
    if X_test is None and Y_true is None and input_dim is not None and output_dim is not None:
        X_test = input_dim
        Y_true = output_dim
        X_tensor = torch.as_tensor(X_test, dtype=torch.float32)
        Y_tensor = torch.as_tensor(Y_true, dtype=torch.float32)
        input_dim = X_tensor.shape[-1]
        output_dim = Y_tensor.shape[-1] if Y_tensor.ndim > 1 else 1
    else:
        X_tensor = torch.as_tensor(X_test, dtype=torch.float32)
        Y_tensor = torch.as_tensor(Y_true, dtype=torch.float32)

    if input_dim is None or output_dim is None:
        raise ValueError("argument error")

    output = forward_pass(phenotype, input_dim, output_dim, X_tensor)
    pred = output[0].squeeze(-1)

    print(f"{'Coordinates (x, y)':<22} | {'Target (True)':<15} | {'Network Output':<15}")
    print("-" * 60)
    for i in range(len(X_tensor)):
        if input_dim == 2:
            coords = f"[{X_tensor[i, 0]:.2f}, {X_tensor[i, 1]:.2f}]"
        else:
            coords = str([round(float(v), 2) for v in X_tensor[i]])
        true_val = int(Y_tensor[i].item())
        pred_val = pred[i].item()
        print(f"{coords:<22} | {true_val:<15} | {pred_val:.4f}")


def test_nn_circle(phenotype: np.ndarray, n_samples: int = 5, seed: int = 99):
    """
    Tests a single organism's phenotype on random points for the circle task
    and displays comparison table.
    """
    input_dim = 2
    output_dim = 1
    X_test, Y_true = generate_circle_data(n_samples=n_samples, seed=seed)
    test_nn(phenotype, input_dim, output_dim, X_test, Y_true)