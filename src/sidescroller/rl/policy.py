"""Shared strict weights loading and inference for playback and evaluation."""
import numpy as np
import torch
from sidescroller.rl.model import DQN
from sidescroller.observations import observation_metadata


def save_policy(model, path, observation_mode='baseline'):
    """Self-describing weights export, deliberately not a resumable trainer state."""
    torch.save({'format_version': 1, 'observation': observation_metadata(observation_mode),
                'state_dict': model.state_dict()}, path)


def load_policy(path, device='cpu', observation_mode='baseline', lr_alpha=1e-4):
    expected = observation_metadata(observation_mode)
    payload = torch.load(path, map_location=device, weights_only=True)
    if 'state_dict' in payload:
        if payload.get('format_version') != 1 or payload.get('observation') != expected:
            raise ValueError('Checkpoint observation representation mismatch')
        weights = payload['state_dict']
    else:
        # Historical bare state_dict exports have exactly the original representation.
        if observation_mode != 'baseline':
            raise ValueError('Historical weights require baseline observation representation')
        weights = payload
    model = DQN(expected['dimension'], 7, lr_alpha=lr_alpha).to(device)
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model


def select_action(model, observation, rng, epsilon=0.0, n_actions=7):
    """Return action, pre-action Q-values, and whether exploration was selected.

    Random policies have no Q-values. Argmax ties choose the first action,
    matching training and playback. RNG is independent of the environment.
    """
    q_values = None
    if model is not None:
        with torch.inference_mode():
            device = next(model.parameters()).device
            q_values = model(torch.as_tensor(observation, device=device)[None])[0].cpu().numpy()
        if not np.isfinite(q_values).all():
            raise FloatingPointError('Nonfinite policy Q-values')
    explore = model is None or (epsilon > 0 and rng.random() < epsilon)
    action = int(rng.integers(n_actions)) if explore else int(q_values.argmax())
    return action, q_values.tolist() if q_values is not None else None, explore
