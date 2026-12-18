from pathlib import Path
# replicate_dir = Path(
# "/projects/bdpa/Jared_sim/spatial_estimation_8970566/simulation_results_20261124_113905_135051/scenario_01_rep_001"
# )

N_TRIALS = 100
N_FOLDS = 3
MAX_EPOCHS = 1000  # Set to None to search over 100, 150, and 200.
RESUME = True
SPATIAL_PENALTY_WEIGHT = 0.1  # Set to 0.0 for the unregularized baseline.


import hashlib
import json
import random
from inspect import getsource

import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import recall_score, precision_score, f1_score

# Training and evaluation defaults from the original script.
SEED = 104
PATIENCE = 15
MIN_DELTA = 1e-6
CENSOR_WEIGHT = 4.0
LOSS_WEIGHTS = (2.0, 1.0, 4.0, 6.0)  # OTB, DBE, censoring, type
T0_COLUMN = 't0'
T0_CONSTANT = None
SELECTION_METRIC = 'combined_loss'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

HIDDEN_ARCHITECTURES = [
    (64,), (128,), (64, 32), (128, 64), (256, 128),
    (128, 64, 32), (256, 128, 64), (500, 500, 500, 500),
]
SEARCH_SPACE = {
    'v_embedding_dim': [4, 8, 12, 20, 32],
    'w_embedding_dim': [4, 8, 12, 20, 32],
    'activation': ['relu', 'gelu', 'silu'],
    'dropout': [0.0, 0.1, 0.2, 0.3, 0.5],
    'lr': [1e-4, 3e-4, 1e-3, 3e-3],
    'weight_decay': [0.0, 1e-5, 1e-4, 1e-3, 0.01],
    'batch_size': [64, 128, 256, 512, 1000],
    'max_epochs': [100, 150, 200],
}
ACTIVATIONS = {'relu': nn.ReLU, 'gelu': nn.GELU, 'silu': nn.SiLU}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_json(path, data):
    # Atomic checkpoint replacement prevents a partially written checkpoint.
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def load_data(path):
    df = pd.read_csv(path)
    required = ['id', 'location', 'cage', 'slot', 'node', 'time',
                'failure_types', 'split', 't0']
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns {missing}. Run export_simulation_for_nn.R first.')
    if df[required].isna().any().any() or not df['id'].is_unique:
        raise ValueError('Missing values or duplicate observation IDs.')
    if not df['failure_types'].isin([0, 1, 2]).all():
        raise ValueError('Simulation event labels must be 0, 1, 2.')
    if not df['split'].isin(['train', 'test']).all():
        raise ValueError('Expected saved train/test split.')
    for col in ['location', 'cage', 'slot', 'node']:
        if (df[col] != np.floor(df[col])).any() or (df[col] < 1).any():
            raise ValueError(f'{col} must contain positive integer indices.')
    numeric = df[['time', 't0']].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric < 0).any():
        raise ValueError('Times must be finite and nonnegative.')
    cens = df['failure_types'].to_numpy() == 0
    if not np.allclose(df.loc[cens, 'time'], df.loc[cens, 't0']):
        raise ValueError('Censored observed times must equal censoring horizons.')
    if (df.loc[~cens, 'time'] > df.loc[~cens, 't0']).any():
        raise ValueError('Observed failure exceeds censoring horizon.')
    X = df[['id', 'location', 'cage', 'slot', 'node', 't0', 'split']].copy()
    # BOTH simulation kernels are already in physical-location order.
    # Do not apply the real-GPU logical permutation again.
    X['phys_ind'] = df['location'].to_numpy(dtype=np.int64) - 1   # phys_ind and logi_ind are identical because the simulation exports both matrices in physical-location order.
    X['logi_ind'] = X['phys_ind']                       
    return X, df['time'].to_numpy(np.float32), df['failure_types'].to_numpy(np.int64)


# COVARIANCE_NAMES = ('Cov_v_otb', 'Cov_w_otb', 'Cov_v_dbe', 'Cov_w_dbe')
CORRELATION_NAMES = ('R_v_otb', 'R_w_otb', 'R_v_dbe', 'R_w_dbe')

def build_dual_correlations(replicate_dir):
    matrices = []
    for name in CORRELATION_NAMES:
        values = np.loadtxt(replicate_dir / (name + '.csv'), delimiter=',', ndmin=2)
        if values.shape[0] != values.shape[1] or not np.isfinite(values).all():
            raise ValueError(f'{name}: expected finite square covariance.')
        if not np.allclose(values, values.T, atol=1e-8):
            raise ValueError(f'{name}: covariance is not symmetric.')
        matrices.append(torch.tensor(values, dtype=torch.float32))
    if len({tuple(m.shape) for m in matrices}) != 1:
        raise ValueError('Covariance dimensions differ.')
    return tuple(matrices)


def stable_cholesky(matrix):
    identity = torch.eye(len(matrix), dtype=matrix.dtype, device=matrix.device)
    for jitter in [0.0, 1e-8, 1e-7, 1e-6, 1e-5]:
        factor, info = torch.linalg.cholesky_ex(matrix + jitter * identity)
        if int(info.max()) == 0:
            return factor
    raise ValueError('Spatial covariance is not positive definite even with jitter.')


class FeaturePreprocessor:
    """One-hot vocabulary and scaling learned only from a training fold."""
    columns = ['cage', 'slot', 'node']

    def fit(self, X):
        dummy = pd.get_dummies(X[self.columns], columns=self.columns, dtype=np.float32)
        self.dummy_columns = dummy.columns.tolist()
        self.scaler = StandardScaler().fit(dummy.to_numpy())
        return self

    def transform(self, X):
        dummy = pd.get_dummies(X[self.columns], columns=self.columns, dtype=np.float32)
        # An unseen category gets zeros in that feature's one-hot block.
        dummy = dummy.reindex(columns=self.dummy_columns, fill_value=0)
        return self.scaler.transform(dummy.to_numpy()).astype(np.float32)


def make_dataset(X, times, types, preprocessor):
    return TensorDataset(
        torch.from_numpy(preprocessor.transform(X)),
        torch.tensor(X['phys_ind'].to_numpy(), dtype=torch.long),
        torch.tensor(X['logi_ind'].to_numpy(), dtype=torch.long),
        torch.tensor(times, dtype=torch.float32),
        torch.tensor(types, dtype=torch.long),
        torch.tensor(X['t0'].to_numpy(), dtype=torch.float32),
    )


SPATIAL_BLOCKS = ('v_otb', 'w_otb', 'v_dbe', 'w_dbe')


class DualFailureTimeSpatialModel(nn.Module):
    def __init__(self, R_v_otb, R_w_otb, R_v_dbe, R_w_dbe, feature_dim, config):
        super().__init__()
        for name, matrix in zip(SPATIAL_BLOCKS, (R_v_otb, R_w_otb, R_v_dbe, R_w_dbe)):
            factor = stable_cholesky(matrix)
            self.register_buffer('L_' + name, factor)
            scaled_factor = F.normalize(factor, dim=1)
            self.register_buffer('target_corr_' + name,
                                 scaled_factor @ scaled_factor.T, persistent=False)
            dim = config['v_embedding_dim' if name.startswith('v') else 'w_embedding_dim']
            setattr(self, 'u_' + name, nn.Parameter(torch.randn(len(matrix), dim)))
        widths = config['hidden_units']
        if not widths or len(config['activations']) != len(widths) or len(config['dropouts']) != len(widths):
            raise ValueError('Specify one activation and dropout for each hidden layer.')
        previous = feature_dim
        layers = []
        for width, activation, dropout in zip(widths, config['activations'], config['dropouts']):
            layers.extend([nn.Linear(previous, width), ACTIVATIONS[activation](), nn.Dropout(dropout)])
            previous = width
        self.shared_fc = nn.Sequential(*layers)
        head_dim = previous + config['v_embedding_dim'] + config['w_embedding_dim']
        self.otb_time_head = nn.Linear(head_dim, 1)
        self.dbe_time_head = nn.Linear(head_dim, 1)

    def forward(self, X, phys_ids, logi_ids):
        # load_data produces ZERO-BASED IDs; do not subtract 1.
        shared = self.shared_fc(X)
        v_otb = (self.L_v_otb @ self.u_v_otb)[phys_ids]
        w_otb = (self.L_w_otb @ self.u_w_otb)[logi_ids]
        v_dbe = (self.L_v_dbe @ self.u_v_dbe)[phys_ids]
        w_dbe = (self.L_w_dbe @ self.u_w_dbe)[logi_ids]
        otb = F.softplus(self.otb_time_head(torch.cat([shared, v_otb, w_otb], dim=1)).squeeze(-1))
        dbe = F.softplus(self.dbe_time_head(torch.cat([shared, v_dbe, w_dbe], dim=1)).squeeze(-1))
        return otb, dbe


def predict_failure(time_pred_otb, time_pred_dbe, t0):
    """Use the earlier head time and classify the outcome by horizon t0."""
    failure_time = torch.minimum(time_pred_otb, time_pred_dbe)
    failure_type = torch.where(time_pred_otb < time_pred_dbe, 1, 2)
    return failure_time, torch.where(failure_time < t0, failure_type, 0)


def calculate_losses(time_pred_otb, time_pred_dbe, time_targets, type_targets,
                     t0_targets, weights, epsilon=0.001):
    """Calculate the supplied loss components and classification metrics."""
    dbe_ind = (type_targets == 2)
    otb_ind = (type_targets == 1)
    cens_ind = (type_targets == 0)

    def masked_mean(values, mask):
        # A minibatch may have no observations of one event type.
        return values[mask].mean() if mask.any() else values.sum() * 0.0

    loss_time_otb = masked_mean((time_pred_otb - time_targets) ** 2, otb_ind)
    loss_time_dbe = masked_mean((time_pred_dbe - time_targets) ** 2, dbe_ind)
    max_violation = torch.max(
        torch.relu(time_targets - time_pred_dbe + epsilon),
        torch.relu(time_targets - time_pred_otb + epsilon),
    )
    loss_time_cens = masked_mean(max_violation ** 2, cens_ind)

    _, type_pred = predict_failure(time_pred_otb, time_pred_dbe, t0_targets)

    neg_exp_otb = torch.exp(-time_pred_otb)
    neg_exp_dbe = torch.exp(-time_pred_dbe)
    neg_exp_t0 = torch.exp(-t0_targets)
    A = neg_exp_otb + neg_exp_dbe + neg_exp_t0
    p_otb = neg_exp_otb / A
    p_dbe = neg_exp_dbe / A
    p_cens = neg_exp_t0 / A
    type_probs = torch.stack([p_cens, p_otb, p_dbe], dim=1)
    loss_type = F.cross_entropy(type_probs, type_targets.long())

    weight_otb, weight_dbe, weight_cens, weight_type = weights
    combined_loss = (weight_otb * loss_time_otb +
                     weight_dbe * loss_time_dbe +
                     weight_cens * loss_time_cens +
                     weight_type * loss_type)

    type_pred_np = type_pred.detach().cpu().numpy()
    type_targets_np = type_targets.detach().cpu().numpy()
    all_labels = np.array([0, 1, 2])
    accuracy = (type_pred == type_targets).float().mean()
    balanced_acc = recall_score(type_targets_np, type_pred_np, labels=all_labels,
                                average='macro', zero_division=0)
    macro_precision = precision_score(type_targets_np, type_pred_np, labels=all_labels,
                                      average='macro', zero_division=0)
    macro_f1 = f1_score(type_targets_np, type_pred_np, labels=all_labels,
                        average='macro', zero_division=0)
    return (type_pred, combined_loss, loss_time_otb, loss_time_dbe,
            loss_time_cens, loss_type, accuracy, balanced_acc, macro_precision, macro_f1)


def spatial_penalty_components(model):
    errors = {}
    for name in SPATIAL_BLOCKS:
        factor = getattr(model, 'L_' + name)
        latent = getattr(model, 'u_' + name)
        target_std = factor.norm(dim=1, keepdim=True)
        embedding = (factor @ latent) / target_std
        gram = (embedding @ embedding.T) / latent.shape[1]
        target_corr = getattr(model, 'target_corr_' + name)
        errors[name] = F.mse_loss(gram, target_corr)
    return errors


def spatial_penalty(model):
    return torch.stack(tuple(spatial_penalty_components(model).values())).mean()


@torch.no_grad()
def evaluate(model, dataset, batch_size=1024):
    model.eval()
    parts = [[], [], [], [], []]
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        X, p, l, times, types, t0 = [a.to(DEVICE) for a in batch]
        otb, dbe = model(X, p, l)
        for bucket, value in zip(parts, [otb, dbe, times, types, t0]):
            bucket.append(value.cpu())
    otb, dbe, observed, types, t0 = [torch.cat(bucket) for bucket in parts]
    (_, total, otb_loss, dbe_loss, cens_loss, type_loss,
     accuracy, balanced_acc, macro_precision, macro_f1) = calculate_losses(
        otb, dbe, observed, types, t0, LOSS_WEIGHTS)
    metrics = {
        'combined_loss': total.item(),
        'loss_time_otb': otb_loss.item(),
        'loss_time_dbe': dbe_loss.item(),
        'loss_time_cens': cens_loss.item(),
        'loss_type': type_loss.item(),
        'accuracy': accuracy.item(),
        'balanced_acc': float(balanced_acc),
        'macro_precision': float(macro_precision),
        'macro_f1': float(macro_f1),
        'n_otb': int((types == 1).sum()),
        'n_dbe': int((types == 2).sum()),
        'n_censored': int((types == 0).sum()),
    }
    spatial_errors = {f'spatial_error_{name}': error.item()
                      for name, error in spatial_penalty_components(model).items()}
    metrics.update(spatial_errors)
    metrics['spatial_penalty'] = float(np.mean(list(spatial_errors.values())))
    return metrics, otb.numpy(), dbe.numpy()

def calculate_real_mse(actual_times, predicted_times, actual_events, predicted_events):
    """
    Calculate the real Mean Squared Error (MSE) for survival time predictions,
    with special handling for cases where both actual and predicted events are 0.
    
    Parameters:
    - actual_times (tensor or array-like): Actual survival times.
    - predicted_times (tensor or array-like): Predicted survival times.
    - actual_events (tensor or array-like): Actual event types (e.g., 'OTB', 'DBE', 'Censored').
    - predicted_events (tensor or array-like): Predicted event types (e.g., 'OTB', 'DBE', 'Censored').
    
    Returns:
    - MSE_real (float): Real MSE with special case handling.
    """
    # Convert to tensors if not already
    if torch.is_tensor(actual_times):
        actual_times = actual_times.detach().clone().to(torch.float32)
        predicted_times = predicted_times.detach().clone().to(torch.float32)
        actual_events = actual_events.detach().clone().to(torch.long)
        predicted_events = predicted_events.detach().clone().to(torch.long)
    else:
        # For numpy arrays, convert to PyTorch tensors
        actual_times = torch.from_numpy(actual_times).float()
        predicted_times = torch.from_numpy(predicted_times).float()
        actual_events = torch.from_numpy(actual_events).long()
        predicted_events = torch.from_numpy(predicted_events).long()
    
    # Calculate time differences
    time_diff = actual_times - predicted_times
    
    # Initialize penalties
    penalty = torch.ones_like(actual_times, dtype=torch.float32)
    
    # Apply special case: if actual_events and predicted_events are both 0, set penalty to 0
    penalty[(actual_events == 0) & (predicted_events == 0)] = 0
    
    # Compute penalized squared error
    squared_error = penalty * (time_diff ** 2)
    
    # Calculate mean and round to 3 decimal places
    MSE_real = float(torch.mean(squared_error).item())
    MSE_real = float(format(MSE_real, '.3f'))
    
    return MSE_real


def calculate_penalized_mse(actual_times, predicted_times, actual_events, predicted_events):
    """
    Calculate the penalized Mean Squared Error (MSE) for survival time predictions.
    
    Parameters:
    - actual_times (tensor or array-like): Actual survival times.
    - predicted_times (tensor or array-like): Predicted survival times.
    - actual_events (tensor or array-like): Actual event types (e.g., 'OTB', 'DBE', 'Censored').
    - predicted_events (tensor or array-like): Predicted event types (e.g., 'OTB', 'DBE', 'Censored').
    
    Returns:
    - penalized_mse (float): Overall penalized MSE.
    """
    if torch.is_tensor(actual_times):
        actual_times = actual_times.detach().clone().to(torch.float32)
        predicted_times = predicted_times.detach().clone().to(torch.float32)
        actual_events = actual_events.detach().clone().to(torch.long)
        predicted_events = predicted_events.detach().clone().to(torch.long)
    else:
        # For numpy arrays, convert to PyTorch tensors
        actual_times = torch.from_numpy(actual_times).float()
        predicted_times = torch.from_numpy(predicted_times).float()
        actual_events = torch.from_numpy(actual_events).long()
        predicted_events = torch.from_numpy(predicted_events).long()

    
    # Calculate time differences
    time_diff = actual_times - predicted_times
    
    # Penalize based on misclassification
    penalty = torch.ones_like(actual_events, dtype=torch.float32)
    penalty[actual_events != predicted_events] = torch.sqrt(torch.tensor(2.0))
    penalty[(actual_events == 0) & (predicted_events == 0)] = 0
    
    # Compute penalized squared error
    squared_error = penalty * (time_diff ** 2)
    MSE_adj = float(torch.mean(squared_error).item())
    MSE_adj = float(format(MSE_adj, '.3f'))
   
    return MSE_adj


def calculate_balanced_penalized_mse(actual_times, predicted_times, actual_events, predicted_events, min_penalty=1.2, max_penalty=3.0):
    """
    Calculate penalized MSE incorporating balanced accuracy principles to address class imbalance,
    with configurable minimum and maximum off-diagonal penalties.
    
    Parameters:
    - actual_times (torch.Tensor): Actual survival times
    - predicted_times (torch.Tensor): Predicted survival times
    - actual_events (torch.Tensor): Actual event types (e.g., 0=censored, 1=OTB, 2=DBE)
    - predicted_events (torch.Tensor): Predicted event types
    - min_penalty (float): Minimum penalty for misclassifications (default: 1.2)
    - max_penalty (float): Maximum penalty for misclassifications (default: 10.0)
    
    Returns:
    - balanced_penalized_mse (float): Class-balanced penalized MSE with configured penalty range
    """
    # Ensure inputs are tensors and on the same device
    if torch.is_tensor(actual_times):
        actual_times = actual_times.detach().clone().to(torch.float32)
        predicted_times = predicted_times.detach().clone().to(torch.float32)
        actual_events = actual_events.detach().clone().to(torch.long)
        predicted_events = predicted_events.detach().clone().to(torch.long)
    else:
        # For numpy arrays, convert to PyTorch tensors
        actual_times = torch.from_numpy(actual_times).float()
        predicted_times = torch.from_numpy(predicted_times).float()
        actual_events = torch.from_numpy(actual_events).long()
        predicted_events = torch.from_numpy(predicted_events).long()
    
    # Calculate time differences
    time_diff = actual_times - predicted_times
    squared_error = time_diff ** 2
    
    # Get unique classes and their counts
    unique_classes = torch.unique(actual_events)
    num_samples = len(actual_events)
    
    # Calculate class counts using tensor operations
    class_counts = {}
    class_weights = {}
    
    for cls in unique_classes:
        count = torch.sum(actual_events == cls).item()
        class_counts[cls.item()] = count
        class_weights[cls.item()] = num_samples / (len(unique_classes) * count)
    
    # Scale weights to fit within the min_penalty and max_penalty range
    weight_values = list(class_weights.values())
    min_weight = min(weight_values)
    max_weight = max(weight_values)
    
    # Linear scaling of weights to the desired penalty range
    adjusted_weights = {}
    for cls_val, weight in class_weights.items():
        if max_weight == min_weight:  # Handle the case where all classes have the same count
            adjusted_weights[cls_val] = min_penalty
        else:
            # Scale to [min_penalty, max_penalty]
            norm_weight = (weight - min_weight) / (max_weight - min_weight)  # Normalize to [0,1]
            adjusted_weights[cls_val] = min_penalty + norm_weight * (max_penalty - min_penalty)
    
    # Apply weights to penalize misclassifications based on balanced accuracy principles
    penalty = torch.ones_like(actual_events, dtype=torch.float32, device=actual_events.device)
    
    # Apply class weights to correct and incorrect classifications
    for true_cls in unique_classes:
        true_cls_val = true_cls.item()
        
        # Correct classifications
        is_correct = (actual_events == true_cls) & (predicted_events == true_cls)
        penalty[is_correct] = 1.0  # Base penalty for correct classification
        
        # Incorrect classifications (higher penalty, adjusted by class weight)
        for pred_cls in unique_classes:
            pred_cls_val = pred_cls.item()
            if pred_cls_val != true_cls_val:
                is_incorrect = (actual_events == true_cls) & (predicted_events == pred_cls)
                # Apply scaled penalty for misclassification
                penalty[is_incorrect] = adjusted_weights[true_cls_val]
    
    # Special case: No penalty for correct censoring prediction
    penalty[(actual_events == 0) & (predicted_events == 0)] = 0
                
    # Compute penalized squared error
    balanced_squared_error = penalty * squared_error
    
    # Calculate mean with 3 decimal precision
    balanced_mse_adj = torch.mean(balanced_squared_error).item()
    balanced_mse_adj = float(f"{balanced_mse_adj:.3f}")
    
    return balanced_mse_adj


def calculate_recall_penalized_mse(actual_times, predicted_times, actual_events, predicted_events):
    """
    Calculate penalized MSE incorporating recall principles to address class imbalance.
    
    Parameters:
    - actual_times (tensor or array-like): Actual survival times
    - predicted_times (tensor or array-like): Predicted survival times
    - actual_events (tensor or array-like): Actual event types (e.g., 0=censored, 1=OTB, 2=DBE)
    - predicted_events (tensor or array-like): Predicted event types
    
    Returns:
    - recall_penalized_mse (float): Recall-weighted penalized MSE
    """
    if torch.is_tensor(actual_times):
        actual_times = actual_times.detach().clone().to(torch.float32)
        predicted_times = predicted_times.detach().clone().to(torch.float32)
        actual_events = actual_events.detach().clone().to(torch.long)
        predicted_events = predicted_events.detach().clone().to(torch.long)
    else:
        # For numpy arrays, convert to PyTorch tensors
        actual_times = torch.from_numpy(actual_times).float()
        predicted_times = torch.from_numpy(predicted_times).float()
        actual_events = torch.from_numpy(actual_events).long()
        predicted_events = torch.from_numpy(predicted_events).long()
    
    # Calculate time differences
    time_diff = actual_times - predicted_times
    squared_error = time_diff ** 2
    
    # Get unique classes
    unique_classes = torch.unique(actual_events)
    
    # Initialize penalty array
    penalty = torch.ones_like(actual_events, dtype=torch.float32)
    
    # Calculate class-specific metrics and penalties
    for cls in unique_classes:
        cls_val = cls.item()
        
        # Calculate recall for this class
        true_positives = torch.sum((actual_events == cls) & (predicted_events == cls)).item()
        actual_class_count = torch.sum(actual_events == cls).item()
        
        # Recall with smoothing to avoid division by zero
        recall = true_positives / max(actual_class_count, 1)
        
        # Inverse recall weight (higher penalty for classes with lower recall)
        inverse_recall_weight = min(2.0, np.log(1 / max(recall, 1e-8)))
        
        # Apply penalties based on classification outcome
        # Correct classifications
        penalty[(actual_events == cls) & (predicted_events == cls)] = 1.0
        
        # Incorrect classifications
        for pred_cls in unique_classes:
            pred_cls_val = pred_cls.item()
            if pred_cls_val != cls_val:
                is_incorrect = (actual_events == cls) & (predicted_events == pred_cls)
                penalty[is_incorrect] = torch.sqrt(torch.tensor(2.0)) * inverse_recall_weight
    
    # Special case: No penalty for correct censoring prediction (class 0)
    penalty[(actual_events == 0) & (predicted_events == 0)] = 0
    
    # Compute penalized squared error
    recall_penalized_squared_error = penalty * squared_error
    
    # Calculate mean with 3 decimal precision
    recall_penalized_mse = float(torch.mean(recall_penalized_squared_error).item())
    recall_penalized_mse = float(format(recall_penalized_mse, '.3f'))
    
    return recall_penalized_mse


def calculate_f1_penalized_mse(actual_times, predicted_times, actual_events, predicted_events):
    """
    Calculate penalized MSE incorporating F1 score principles to address class imbalance.
    
    Parameters:
    - actual_times (tensor or array-like): Actual survival times
    - predicted_times (tensor or array-like): Predicted survival times
    - actual_events (tensor or array-like): Actual event types (e.g., 0=censored, 1=OTB, 2=DBE)
    - predicted_events (tensor or array-like): Predicted event types
    
    Returns:
    - f1_penalized_mse (float): F1-weighted penalized MSE
    """
    # Convert to tensors if not already
    if torch.is_tensor(actual_times):
       actual_times = actual_times.detach().clone().to(torch.float32)
       predicted_times = predicted_times.detach().clone().to(torch.float32)
       actual_events = actual_events.detach().clone().to(torch.long)
       predicted_events = predicted_events.detach().clone().to(torch.long)
    else:
    # For numpy arrays, convert to PyTorch tensors
       actual_times = torch.from_numpy(actual_times).float()
       predicted_times = torch.from_numpy(predicted_times).float()
       actual_events = torch.from_numpy(actual_events).long()
       predicted_events = torch.from_numpy(predicted_events).long()
    
    # Calculate time differences
    time_diff = actual_times - predicted_times
    squared_error = time_diff ** 2
    
    # Get unique classes
    unique_classes = torch.unique(actual_events)
    
    # Initialize penalty array
    penalty = torch.ones_like(actual_events, dtype=torch.float32)
    
    # Calculate class-specific metrics and penalties
    for cls in unique_classes:
        cls_val = cls.item()
        
        # True positives, false positives, false negatives for this class
        true_positives = torch.sum((actual_events == cls) & (predicted_events == cls)).item()
        false_positives = torch.sum((actual_events != cls) & (predicted_events == cls)).item()
        false_negatives = torch.sum((actual_events == cls) & (predicted_events != cls)).item()
        
        # Precision and recall (with smoothing to avoid division by zero)
        precision = true_positives / max(true_positives + false_positives, 1)
        recall = true_positives / max(true_positives + false_negatives, 1)
        
        # F1 score (harmonic mean of precision and recall)
        f1 = 2 * (precision * recall) / max(precision + recall, 1e-8)
        
        # Calculate inverse F1 weight
        inverse_f1_weight = min(2.0, np.log(1 / max(f1, 1e-8)))
        
        # Apply penalties based on classification outcome
        # Correct classifications
        penalty[(actual_events == cls) & (predicted_events == cls)] = 1.0
        
        # Incorrect classifications
        for pred_cls in unique_classes:
            pred_cls_val = pred_cls.item()
            if pred_cls_val != cls_val:
                is_incorrect = (actual_events == cls) & (predicted_events == pred_cls)
                penalty[is_incorrect] = torch.sqrt(torch.tensor(2.0)) * inverse_f1_weight
    
    # Special case: No penalty for correct censoring prediction (class 0)
    penalty[(actual_events == 0) & (predicted_events == 0)] = 0
    
    # Compute penalized squared error
    f1_penalized_squared_error = penalty * squared_error
    
    # Calculate mean with 3 decimal precision
    f1_penalized_mse = float(torch.mean(f1_penalized_squared_error).item())
    f1_penalized_mse = float(format(f1_penalized_mse, '.3f'))
    
    return f1_penalized_mse


def calculate_dual_weighted_penalized_mse(actual_times, predicted_times, actual_events, predicted_events, 
                                         balance_weight=0.5, f1_weight=0.5,
                                         min_penalty=1.2, max_penalty=3.0):
    """
    Calculate Dual-Weighted Penalized MSE (DW-PMSE) with bounded penalties - PyTorch version.
    
    Parameters:
    - actual_times (torch.Tensor): Actual survival times
    - predicted_times (torch.Tensor): Predicted survival times
    - actual_events (torch.Tensor): Actual event types (e.g., 0=censored, 1=OTB, 2=DBE)
    - predicted_events (torch.Tensor): Predicted event types
    - balance_weight (float): Weight for the class-balanced component (default: 0.5)
    - f1_weight (float): Weight for the F1-based component (default: 0.5)
    - min_penalty (float): Minimum penalty value for misclassifications (default: 1.2)
    - max_penalty (float): Maximum penalty value for misclassifications (default: 3.0)
    
    Returns:
    - dw_penalized_mse (torch.Tensor): Bounded Dual-Weighted Penalized MSE
    """
    
    if torch.is_tensor(actual_times):
        actual_times = actual_times.detach().clone().to(torch.float32)
        predicted_times = predicted_times.detach().clone().to(torch.float32)
        actual_events = actual_events.detach().clone().to(torch.long)
        predicted_events = predicted_events.detach().clone().to(torch.long)
    else:
        # For numpy arrays, convert to PyTorch tensors
        actual_times = torch.from_numpy(actual_times).float()
        predicted_times = torch.from_numpy(predicted_times).float()
        actual_events = torch.from_numpy(actual_events).long()
        predicted_events = torch.from_numpy(predicted_events).long()
    
    # Calculate time differences
    time_diff = actual_times - predicted_times
    squared_error = time_diff ** 2
    
    # Get unique classes and their counts
    unique_classes = torch.unique(actual_events)
    num_samples = actual_events.shape[0]
    
    # Calculate class counts
    class_counts = {}
    class_weights = {}
    for cls in unique_classes:
        count = torch.sum(actual_events == cls).item()
        class_counts[cls.item()] = count
        class_weights[cls.item()] = num_samples / (len(unique_classes) * count)
    
    # Initialize penalty tensor
    device=actual_events.device
    penalty = torch.ones_like(actual_events, dtype=torch.float32, device=device)
    
    # Calculate class-specific F1 metrics
    f1_weights = {}
    for cls in unique_classes:
        cls_val = cls.item()
        
        # True positives, false positives, false negatives for this class
        true_positives = torch.sum((actual_events == cls) & (predicted_events == cls)).float()
        false_positives = torch.sum((actual_events != cls) & (predicted_events == cls)).float()
        false_negatives = torch.sum((actual_events == cls) & (predicted_events != cls)).float()
        
        # Precision and recall (with smoothing to avoid division by zero)
        precision = true_positives / torch.max(true_positives + false_positives, torch.tensor(1.0, device=device))
        recall = true_positives / torch.max(true_positives + false_negatives, torch.tensor(1.0, device=device))
        
        # F1 score (harmonic mean of precision and recall)
        f1 = 2 * (precision * recall) / torch.max(precision + recall, torch.tensor(1e-8, device=device))
        
        # Calculate inverse F1 weight (capped at 5.0)
        f1_weights[cls_val] = torch.min(torch.tensor(5.0, device=device), 
                                       torch.log(1 / torch.max(f1, torch.tensor(1e-8, device=device)))).item()
    
    # Calculate raw penalties for each class
    raw_penalties = {}
    sqrt_2 = torch.sqrt(torch.tensor(2.0, device=device))
    
    for cls in unique_classes:
        cls_val = cls.item()
        balance_penalty = sqrt_2 * class_weights[cls_val]
        f1_penalty = sqrt_2 * f1_weights[cls_val]
        raw_penalties[cls_val] = (balance_weight * balance_penalty) + (f1_weight * f1_penalty)
    
    # Find min and max raw penalties (excluding class 0)
    non_zero_penalties = [p for c, p in raw_penalties.items() if c != 0]
    if non_zero_penalties:
        min_raw = min(non_zero_penalties)
        max_raw = max(non_zero_penalties)
        
        # Create scaling function to map from [min_raw, max_raw] to [min_penalty, max_penalty]
        def scale_penalty(p):
            if max_raw == min_raw:  # Avoid division by zero
                return min_penalty
            return min_penalty + (max_penalty - min_penalty) * (p - min_raw) / (max_raw - min_raw)
    else:
        # If there are no non-zero classes, use default scaling
        def scale_penalty(p):
            return min_penalty
    
    # Apply bounded dual-weighted penalties
    for true_cls in unique_classes:
        true_cls_val = true_cls.item()
        
        # Correct classifications
        is_correct = (actual_events == true_cls) & (predicted_events == true_cls)
        penalty[is_correct] = 1.0
        
        # Incorrect classifications
        for pred_cls in unique_classes:
            pred_cls_val = pred_cls.item()
            if pred_cls_val != true_cls_val:
                is_incorrect = (actual_events == true_cls) & (predicted_events == pred_cls)
                
                # Scale the penalty to be within bounds
                if true_cls_val != 0:  # Skip scaling for class 0
                    scaled_penalty = scale_penalty(raw_penalties[true_cls_val])
                    penalty[is_incorrect] = scaled_penalty
                else:
                    # For class 0, use the minimum penalty
                    penalty[is_incorrect] = min_penalty
    
    # Special case: No penalty for correct censoring prediction
    penalty[(actual_events == 0) & (predicted_events == 0)] = 0
    
    # Compute bounded dual-weighted penalized squared error
    bounded_dw_penalized_squared_error = penalty * squared_error
    
    # Calculate mean with 3 decimal precision
    bounded_dw_penalized_mse = torch.mean(bounded_dw_penalized_squared_error)
    # bounded_dw_penalized_mse = torch.round(bounded_dw_penalized_mse * 1000) / 1000
    bounded_dw_penalized_mse = float(f"{bounded_dw_penalized_mse:.3f}")
    return bounded_dw_penalized_mse


def _failure_inputs(actual_times, predicted_times, actual_events, predicted_events=None):
    """Select actual OTB/DBE failures, regardless of the predicted event."""
    actual_times = torch.as_tensor(actual_times, dtype=torch.float32).detach().reshape(-1)
    device = actual_times.device
    predicted_times = torch.as_tensor(predicted_times, dtype=torch.float32, device=device).detach().reshape(-1)
    actual_events = torch.as_tensor(actual_events, dtype=torch.long, device=device).detach().reshape(-1)
    mask = (actual_events == 1) | (actual_events == 2)
    squared_error = (actual_times[mask] - predicted_times[mask]) ** 2
    predicted = None if predicted_events is None else torch.as_tensor(
        predicted_events, dtype=torch.long, device=device).detach().reshape(-1)[mask]
    return squared_error, actual_events[mask], predicted


def calculate_failure_mse(actual_times, predicted_times, actual_events, predicted_events=None):
    """Original sum of cause-specific MSEs; undefined if either cause is absent."""
    errors, events, _ = _failure_inputs(actual_times, predicted_times, actual_events)
    if not (events == 1).any() or not (events == 2).any():
        return None
    return float(f"{(errors[events == 1].mean() + errors[events == 2].mean()).item():.3f}")


def calculate_standard_failure_mse(actual_times, predicted_times, actual_events, predicted_events=None):
    """Mean squared error over all observed failures."""
    errors, _, _ = _failure_inputs(actual_times, predicted_times, actual_events)
    return float(f"{errors.mean().item():.3f}") if errors.numel() else None


def calculate_balanced_failure_mse(actual_times, predicted_times, actual_events, predicted_events=None):
    """Average of OTB and DBE MSEs, giving each cause equal weight."""
    errors, events, _ = _failure_inputs(actual_times, predicted_times, actual_events)
    if not (events == 1).any() or not (events == 2).any():
        return None
    value = (errors[events == 1].mean() + errors[events == 2].mean()) / 2
    return float(f"{value.item():.3f}")


def calculate_fail_penalized_mse(actual_times, predicted_times, actual_events, predicted_events):
    """Failure-only weighted MSE, using sqrt(2) for every misclassification."""
    errors, events, predicted = _failure_inputs(actual_times, predicted_times, actual_events, predicted_events)
    if not errors.numel():
        return None
    penalty = torch.ones_like(errors)
    penalty[events != predicted] = 2.0 ** 0.5
    return float(f"{(penalty * errors).mean().item():.3f}")


def calculate_fail_balanced_penalized_mse(actual_times, predicted_times, actual_events,
                                          predicted_events, min_penalty=1.2, max_penalty=3.0):
    """Failure-only weighted MSE with inverse-frequency, min-max scaled penalties."""
    errors, events, predicted = _failure_inputs(actual_times, predicted_times, actual_events, predicted_events)
    if not errors.numel():
        return None
    classes, counts = torch.unique(events, return_counts=True)
    weights = errors.numel() / (classes.numel() * counts.to(torch.float64))
    low, high = weights.min(), weights.max()
    if high == low:
        adjusted = torch.full_like(weights, min_penalty)
    else:
        adjusted = min_penalty + (weights - low) / (high - low) * (max_penalty - min_penalty)
    penalty = torch.ones_like(errors)
    for cls, weight in zip(classes, adjusted):
        # Include every incorrect prediction, including predicted censoring (0).
        penalty[(events == cls) & (predicted != events)] = weight.item()
    return float(f"{(penalty * errors).mean().item():.3f}")


FAILURE_MSE_METRICS = (
    'failure_mse', 'standard_failure_mse', 'balanced_failure_mse',
    'fail_penalized_mse', 'fail_balanced_penalized_mse',
)


def make_predictions(dataset, predicted_otb, predicted_dbe):
    observed_time, true_type, t0 = dataset.tensors[-3:]
    predicted_time, predicted_type = predict_failure(
        torch.from_numpy(predicted_otb), torch.from_numpy(predicted_dbe), t0
    )
    predicted_type = predicted_type.numpy()
    return pd.DataFrame({
        'observed_time': observed_time.numpy(),
        'true_type': true_type.numpy(), 'predicted_otb_time': predicted_otb,
        'predicted_dbe_time': predicted_dbe,
        't0': t0.numpy(),
        'predicted_failure_time': predicted_time.numpy(),
        'predicted_failure_type': predicted_type,
        'predicted_failure_type_label': np.array(['censor', 'OTB', 'DBE'])[predicted_type],
    })


def save_predictions(path, ids, dataset, predicted_otb, predicted_dbe):
    predictions = make_predictions(dataset, predicted_otb, predicted_dbe)
    predictions.insert(0, 'id', ids)
    predictions.to_csv(path, index=False)
    return predictions


def calculate_mse_variants(predictions):
    """Score the observed times and final predictions from a single split."""
    observed_time = predictions['observed_time'].to_numpy()
    predicted_time = predictions['predicted_failure_time'].to_numpy()
    true_type = predictions['true_type'].to_numpy()
    predicted_type = predictions['predicted_failure_type'].to_numpy()
    args = (observed_time, predicted_time, true_type, predicted_type)
    metrics = {
        'real_mse': calculate_real_mse(*args),
        'penalized_mse': calculate_penalized_mse(*args),
        'balanced_penalized_mse': calculate_balanced_penalized_mse(*args),
        'recall_penalized_mse': calculate_recall_penalized_mse(*args),
        'f1_penalized_mse': calculate_f1_penalized_mse(*args),
        'dual_weighted_penalized_mse': calculate_dual_weighted_penalized_mse(*args),
        'failure_mse': calculate_failure_mse(*args),
        'standard_failure_mse': calculate_standard_failure_mse(*args),
        'balanced_failure_mse': calculate_balanced_failure_mse(*args),
        'fail_penalized_mse': calculate_fail_penalized_mse(*args),
        'fail_balanced_penalized_mse': calculate_fail_balanced_penalized_mse(*args),
    }
    return metrics
    
def objective(metrics):
    value = metrics[SELECTION_METRIC]
    if value is None:
        raise ValueError('Selected metric has no observed failures in this fold.')
    return value


def fit_model(model, training, config, validation=None, epochs=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    loader = DataLoader(training, batch_size=config['batch_size'], shuffle=True, drop_last=False)
    best_score, best_state, best_epoch, stale = np.inf, None, 0, 0
    max_epochs = epochs or config['max_epochs']
    for epoch in range(1, max_epochs + 1):
        model.train()  # Reactivate dropout after each validation step.
        for batch in loader:
            X, p, l, times, types, t0 = [a.to(DEVICE) for a in batch]
            optimizer.zero_grad(set_to_none=True)
            otb_pred, dbe_pred = model(X, p, l)
            loss = calculate_losses(otb_pred, dbe_pred, times, types, t0,  config["loss_weights"])[1]
            if SPATIAL_PENALTY_WEIGHT:
                loss = loss + SPATIAL_PENALTY_WEIGHT * spatial_penalty(model)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss.')
            loss.backward()
            optimizer.step()
        if validation is not None:
            metrics, _, _ = evaluate(model, validation)
            score = objective(metrics)
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite validation score.')
            if score < best_score - MIN_DELTA:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if stale >= PATIENCE:
                break
        else:
            # The extra evaluation pass must not affect the next epoch's shuffle.
            with torch.random.fork_rng(devices=[]):
                _, predicted_otb, predicted_dbe = evaluate(model, training)
            predictions = make_predictions(training, predicted_otb, predicted_dbe)
            mse = calculate_mse_variants(predictions)
            mse_summary = ' | '.join(
                f'{name}={value:.4f}' if value is not None and np.isfinite(value)
                else f'{name}=NA'
                for name, value in mse.items()
            )
            print(f'    Epoch {epoch}/{max_epochs} [train] {mse_summary}', flush=True)
    if validation is not None:
        if best_state is None:
            raise RuntimeError('No valid validation checkpoint.')
        model.load_state_dict(best_state)
    return best_epoch if validation is not None else epoch

def generate_weight_grid(units=10):
    candidates = []

    for a in range(1, units):
        for b in range(1, units - a):
            for c in range(1, units - a - b):
                d = units - a - b - c

                if d >= 1:
                    candidates.append(
                        (a / units, b / units, c / units, d / units)
                    )

    return candidates


LOSS_WEIGHT_GRID = generate_weight_grid()
assert len(LOSS_WEIGHT_GRID) == 84


def sample_configs(max_epochs):
    rng = random.Random(SEED)
    search_space = {**SEARCH_SPACE}
    if max_epochs is not None:
        search_space['max_epochs'] = [max_epochs]
    configs, seen = [], set()
    while len(configs) < N_TRIALS:
        widths = list(rng.choice(HIDDEN_ARCHITECTURES))
        config = {name: rng.choice(values) for name, values in search_space.items()
                  if name not in ['activation', 'dropout']}
        config.update(hidden_units=widths,
                      activations=[rng.choice(SEARCH_SPACE['activation']) for _ in widths],
                      dropouts=[rng.choice(SEARCH_SPACE['dropout']) for _ in widths],
                      loss_weights=list(rng.choice(LOSS_WEIGHT_GRID)))
        key = json.dumps(config, sort_keys=True)
        if key not in seen:
            configs.append(config)
            seen.add(key)
    return configs


def print_fold_metrics(record, restored=False):
    suffix = ' (restored from checkpoint)' if restored else ''
    print(
        f"  Fold {record['fold']}: {SELECTION_METRIC}={record[SELECTION_METRIC]:.6f}; "
        f"spatial penalty={record['spatial_penalty']:.6f}; "
        f"best epoch={record['best_epoch']}{suffix}",
        flush=True,
    )
    mse_summary = ' | '.join(
        f'{name}={value:.4f}' if value is not None and np.isfinite(value) else f'{name}=NA'
        for name, value in record['mse_variants'].items()
    )
    print(f'    Validation MSE: {mse_summary}', flush=True)


def run_random_search(X, times, types, R_v_otb, R_w_otb, R_v_dbe, R_w_dbe,
                      save_dir, max_epochs):
    save_dir.mkdir(parents=True, exist_ok=True)
    trials_dir = save_dir / 'trials'
    trials_dir.mkdir(parents=True, exist_ok=True)
    if SELECTION_METRIC != 'combined_loss':
        raise ValueError('Unsupported SELECTION_METRIC.')
    if np.bincount(types, minlength=3).min() < N_FOLDS:
        raise ValueError('Each event class needs at least N_FOLDS training observations.')
    configs = sample_configs(max_epochs)
    signature_data = {
        'configs': configs, 'folds': N_FOLDS, 'seed': SEED, 'patience': PATIENCE,
        'metric': SELECTION_METRIC, 'censor_weight': CENSOR_WEIGHT,
        'loss_weights': LOSS_WEIGHTS, 't0_column': T0_COLUMN, 't0_constant': T0_CONSTANT,
        'spatial_penalty_weight': SPATIAL_PENALTY_WEIGHT, 'min_delta': MIN_DELTA,
        'data_hash': hashlib.sha256(pd.util.hash_pandas_object(X, index=True).values.tobytes()
                                    + times.tobytes() + types.tobytes()).hexdigest(),
        'covariance_hash': hashlib.sha256(b''.join(m.cpu().numpy().tobytes() for m in [R_v_otb, R_w_otb, R_v_dbe, R_w_dbe])).hexdigest(),
        'code_hash': hashlib.sha256(
            '\n'.join(getsource(component) for component in (
                set_seed, load_data, stable_cholesky, FeaturePreprocessor.fit,
                FeaturePreprocessor.transform, make_dataset,
                DualFailureTimeSpatialModel.__init__, DualFailureTimeSpatialModel.forward,
                predict_failure, spatial_penalty_components,
                calculate_losses, spatial_penalty, evaluate, objective, fit_model,
                _failure_inputs, calculate_standard_failure_mse,
                calculate_balanced_failure_mse, calculate_fail_penalized_mse,
                calculate_fail_balanced_penalized_mse,
                calculate_mse_variants, calculate_failure_mse,
                run_random_search,
            )).encode()
        ).hexdigest(),
    }
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    checkpoint = save_dir / 'search_checkpoint.json'
    results = []
    in_progress = None
    if RESUME and checkpoint.exists():
        previous = json.loads(checkpoint.read_text())
        if previous['signature'] != signature:
            raise ValueError('Run settings/data changed. Use a new output_dir or set RESUME=False.')
        results = previous['results']
        in_progress = previous.get('in_progress')
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(X, types))
    # Fit preprocessing separately inside each training fold.
    fold_data = []
    for train, val in folds:
        pre = FeaturePreprocessor().fit(X.iloc[train])
        fold_data.append((make_dataset(X.iloc[train], times[train], types[train], pre),
                          make_dataset(X.iloc[val], times[val], types[val], pre)))
    completed = {r['trial'] for r in results}
    save_json(save_dir / 'sampled_parameters.json', configs)
    for trial, config in enumerate(configs, 1):
        if trial in completed:
            continue
        print(f'\nTrial {trial}/{len(configs)}: {config}', flush=True)
        trial_path = trials_dir / f'trial_{trial:04d}.json'
        fold_results = (list(in_progress['fold_results'])
                        if in_progress and in_progress['trial'] == trial else [])
        finished_folds = {r['fold']: r for r in fold_results}
        save_json(trial_path, {'trial': trial, 'parameters': config,
                               'status': 'running', 'fold_results': fold_results})
        for fold_number, (training, validation) in enumerate(fold_data, 1):
            if fold_number in finished_folds:
                print_fold_metrics(finished_folds[fold_number], restored=True)
                continue
            # Same seed per fold across candidates, reducing initialization noise.
            set_seed(SEED + fold_number)
            model = DualFailureTimeSpatialModel(R_v_otb, R_w_otb, R_v_dbe, R_w_dbe, training.tensors[0].shape[1], config).to(DEVICE)
            best_epoch = fit_model(model, training, config, validation)
            metrics, predicted_otb, predicted_dbe = evaluate(model, validation)
            predictions = make_predictions(validation, predicted_otb, predicted_dbe)
            fold_record = {
                'fold': fold_number,
                'best_epoch': best_epoch,
                **metrics,
                'mse_variants': calculate_mse_variants(predictions),
            }
            fold_results.append(fold_record)
            save_json(checkpoint, {
                'signature': signature, 'results': results,
                'in_progress': {'trial': trial, 'parameters': config,
                                'fold_results': fold_results},
            })
            # Persist immediately, even if a later fold is interrupted.
            save_json(trial_path, {'trial': trial, 'parameters': config,
                                   'status': 'running', 'fold_results': fold_results})
            print_fold_metrics(fold_record)
            del model
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()
        scores = [objective(r) for r in fold_results]
        record = {'trial': trial, 'parameters': config, 'objective_mean': float(np.mean(scores)),
                  'objective_std': float(np.std(scores)), 'fold_results': fold_results}
        record['status'] = 'completed'
        save_json(trial_path, record)
        results.append(record)
        save_json(checkpoint, {'signature': signature, 'results': results,
                               'in_progress': None})
        in_progress = None
        # One row per completed parameter combination, in trial order.
        summary_rows = []
        for r in results:
            row = {'trial': r['trial'], 'objective_mean': r['objective_mean'],
                   'objective_std': r['objective_std'], **r['parameters']}
            for key, value in list(row.items()):
                if isinstance(value, (list, tuple)):
                    row[key] = json.dumps(value)
            for metric in ['combined_loss', 'loss_time_otb', 'loss_time_dbe',
                           'loss_time_cens', 'loss_type', 'accuracy',
                           'balanced_acc', 'macro_precision', 'macro_f1',
                           'spatial_penalty', *(f'spatial_error_{name}' for name in SPATIAL_BLOCKS)]:
                values = [f[metric] for f in r['fold_results'] if f[metric] is not None]
                row[metric + '_mean'] = float(np.mean(values)) if values else None
                row[metric + '_std'] = float(np.std(values)) if values else None
            for metric in FAILURE_MSE_METRICS:
                values = [f['mse_variants'][metric] for f in r['fold_results']
                          if f['mse_variants'][metric] is not None]
                row[metric + '_mean'] = float(np.mean(values)) if values else None
                row[metric + '_std'] = float(np.std(values)) if values else None
            row['best_epochs'] = json.dumps([f['best_epoch'] for f in r['fold_results']])
            summary_rows.append(row)
        summary_path = save_dir / 'all_parameter_results.csv'
        temporary = summary_path.with_suffix('.csv.tmp')
        pd.DataFrame(summary_rows).to_csv(temporary, index=False)
        temporary.replace(summary_path)
        ranked = sorted(results, key=lambda r: r['objective_mean'])
        pd.DataFrame([{'trial': r['trial'], 'objective_mean': r['objective_mean'],
                       'objective_std': r['objective_std'], **r['parameters']} for r in ranked]).to_csv(
                           save_dir / 'search_ranked.csv', index=False)
        save_json(save_dir / 'best_parameters.json', ranked[0])
    return min(results, key=lambda r: r['objective_mean'])

def train_spatial_model(replicate_dir, output_dir, max_epochs=None, covar_true = False):
    if N_TRIALS < 1 or N_FOLDS < 2 or (max_epochs is not None and max_epochs < 1):
        raise ValueError('Use N_TRIALS >= 1, N_FOLDS >= 2, and MAX_EPOCHS >= 1 or None.')
    if not np.isfinite(SPATIAL_PENALTY_WEIGHT) or SPATIAL_PENALTY_WEIGHT < 0:
        raise ValueError('SPATIAL_PENALTY_WEIGHT must be finite and nonnegative.')
    data_path = replicate_dir / 'nn_simulation_data.csv'
    required_paths = [data_path, *(replicate_dir / f'{name}.csv' for name in (CORRELATION_NAMES if covar_true else ('R_v_hat', 'R_w_hat')))]
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            'Check replicate_dir and the files from export_simulation_for_nn.R. Missing files:\n'
            + '\n'.join(missing)
        )

    set_seed(SEED)
    print(f'Device: {DEVICE}', flush=True)
    X, times, types = load_data(data_path)
    # Preserve the simulation's original split within locations.
    train = np.flatnonzero(X['split'].to_numpy() == 'train')
    test = np.flatnonzero(X['split'].to_numpy() == 'test')
    if not len(train) or not len(test):
        raise ValueError('Both saved splits must be nonempty.')
    X_train, X_test = X.iloc[train], X.iloc[test]

    if covar_true==False:
        R_v_hat_path = replicate_dir / "R_v_hat.csv"
        R_w_hat_path = replicate_dir / "R_w_hat.csv"

        R_v_hat = torch.as_tensor(
            pd.read_csv(R_v_hat_path, header=None).to_numpy(),
            dtype=torch.float32,
        )
        R_w_hat = torch.as_tensor(
            pd.read_csv(R_w_hat_path, header=None).to_numpy(),
            dtype=torch.float32,
        )

        R_v_otb, R_w_otb = R_v_hat, R_w_hat
        R_v_dbe, R_w_dbe = R_v_hat, R_w_hat
    else:
        R_v_otb, R_w_otb, R_v_dbe, R_w_dbe = build_dual_correlations(replicate_dir)   # currently inputing covariance not R
    if X['phys_ind'].max() >= len(R_v_otb):
        raise ValueError('Location index exceeds covariance dimensions.')
    best = run_random_search(
        X_train, times[train], types[train], R_v_otb, R_w_otb, R_v_dbe, R_w_dbe,
        output_dir, max_epochs,
    )
    config = best['parameters']
    # Refit using all training data for the median CV-selected epoch count.
    final_epochs = max(1, int(round(np.median([r['best_epoch'] for r in best['fold_results']]))))
    preprocessor = FeaturePreprocessor().fit(X_train)
    training = make_dataset(X_train, times[train], types[train], preprocessor)
    testing = make_dataset(X_test, times[test], types[test], preprocessor)
    set_seed(SEED)
    model = DualFailureTimeSpatialModel(R_v_otb, R_w_otb, R_v_dbe, R_w_dbe, training.tensors[0].shape[1], config).to(DEVICE)
    print(f'\n{replicate_dir.name}: refitting best trial {best["trial"]} on the full training split',
          flush=True)
    fit_model(model, training, config, epochs=final_epochs)
    metrics, predicted_otb, predicted_dbe = evaluate(model, testing)
    torch.save({
        'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'config': config, 'feature_dim': training.tensors[0].shape[1],
        'R_v_otb': R_v_otb, 'R_w_otb': R_w_otb,
        'R_v_dbe': R_v_dbe, 'R_w_dbe': R_w_dbe, 'final_epochs': final_epochs,
        'dummy_columns': preprocessor.dummy_columns,
        'scaler_mean': preprocessor.scaler.mean_.tolist(),
        'scaler_scale': preprocessor.scaler.scale_.tolist(),
        'censor_weight': CENSOR_WEIGHT, 'spatial_penalty_weight': SPATIAL_PENALTY_WEIGHT,
        'selection_metric': SELECTION_METRIC,
        'loss_weights': LOSS_WEIGHTS, 't0_column': T0_COLUMN, 't0_constant': T0_CONSTANT,
        'train_indices': train.tolist(), 'test_indices': test.tolist(),
    }, output_dir / 'best_dual_failure_time_model.pt')
    test_predictions = save_predictions(
        output_dir / 'test_predictions.csv', X_test['id'].to_numpy(), testing,
        predicted_otb, predicted_dbe,
    )
    metrics.update(calculate_mse_variants(test_predictions))
    save_json(output_dir / 'test_metrics.json', metrics)
    train_metrics, train_predicted_otb, train_predicted_dbe = evaluate(model, training)
    train_predictions = save_predictions(
        output_dir / 'train_predictions.csv', X_train['id'].to_numpy(), training,
        train_predicted_otb, train_predicted_dbe,
    )
    train_metrics.update(calculate_mse_variants(train_predictions))
    save_json(output_dir / 'train_metrics.json', train_metrics)
    print('\nBEST PARAMETERS:', json.dumps(config, indent=2))
    print('Final refit epochs:', final_epochs)
    print('Held-out test metrics:', json.dumps(metrics, indent=2))
    print('Outputs saved to:', output_dir.resolve())
    return model, best, metrics



def main():
    global DEVICE, N_TRIALS, N_FOLDS, MAX_EPOCHS, RESUME, SPATIAL_PENALTY_WEIGHT
    parser = argparse.ArgumentParser(description="Train the physical and logical spatial neural network for one scenario and replicate.")
    parser.add_argument('--simulation-dir', type=Path, required=True)
    parser.add_argument('--scenario', type=int, choices=range(1, 5), required=True)
    parser.add_argument('--replicate', type=int, required=True)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--output-dir', '--output_dir', type=Path, default=Path('simulation_results'),
                        help='Results root; relative paths are based on the Python script directory (default: simulation_results)')
    parser.add_argument('--n-trials', type=int, default=N_TRIALS)
    parser.add_argument('--n-folds', type=int, default=N_FOLDS)
    parser.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    parser.add_argument('--spatial-penalty-weight', type=float, default=SPATIAL_PENALTY_WEIGHT)
    correlation = parser.add_mutually_exclusive_group()
    correlation.add_argument('--covar-true', '--no-estimated-correlation', dest='covar_true', action='store_true', help='Use true correlation matrices')
    correlation.add_argument('--estimated-correlation', dest='covar_true', action='store_false', help='Use R_v_hat.csv and R_w_hat.csv (default)')
    parser.set_defaults(covar_true=False)
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()
    if args.replicate < 1:
        parser.error('--replicate must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable in this Python environment')
    if args.device != 'auto':
        DEVICE = torch.device(args.device)
    N_TRIALS, N_FOLDS, MAX_EPOCHS = args.n_trials, args.n_folds, args.max_epochs
    SPATIAL_PENALTY_WEIGHT = args.spatial_penalty_weight
    RESUME = not args.no_resume
    replicate_name = f'scenario_{args.scenario:02d}_rep_{args.replicate:03d}'
    replicate_dir = args.simulation_dir / replicate_name
    suffix = 'covar_true' if args.covar_true else 'covar_hat'
    # Use the directory containing this Python file as the home output folder.
    script_dir = Path(__file__).resolve().parent
    output_root = args.output_dir.expanduser()
    if not output_root.is_absolute():
        output_root = script_dir / output_root
    output_base = output_root / 'both_spatial' / args.simulation_dir.name
    output_dir = output_base / replicate_name / suffix
    print(f'Input: {replicate_dir}\nOutput: {output_dir}', flush=True)
    print('Correlation source:', 'true' if args.covar_true else 'estimated', flush=True)
    model, best_trial, metrics = train_spatial_model(replicate_dir, output_dir, max_epochs=MAX_EPOCHS, covar_true=args.covar_true)
    # Separate result files prevent parallel Slurm tasks overwriting a shared CSV.
    pd.DataFrame([{'scenario': args.scenario, 'replicate': args.replicate, **metrics}]).to_csv(output_dir / 'result.csv', index=False)


if __name__ == '__main__':
    main()
