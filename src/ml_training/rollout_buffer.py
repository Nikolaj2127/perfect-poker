import torch
import numpy as np

class RolloutBuffer:
    """Buffer that statically allocates tensors for batched PPO training.
    
    Collects N_STEPS of transitions across N_WORKERS simultaneously.
    """

    def __init__(self, num_steps: int, num_workers: int, state_dim: int, action_dim: int, device: str):
        self.num_steps = num_steps
        self.num_workers = num_workers
        self.device = device
        
        # Pre-allocate dense tensors on device to avoid CPU<->GPU copies during training
        self.states = torch.zeros((num_steps, num_workers, state_dim), dtype=torch.float32, device=device)
        self.masks = torch.zeros((num_steps, num_workers, action_dim), dtype=torch.bool, device=device)
        self.actions = torch.zeros((num_steps, num_workers), dtype=torch.long, device=device)
        self.rewards = torch.zeros((num_steps, num_workers), dtype=torch.float32, device=device)
        self.dones = torch.zeros((num_steps, num_workers), dtype=torch.bool, device=device)
        self.log_probs = torch.zeros((num_steps, num_workers), dtype=torch.float32, device=device)
        self.hidden_states = torch.zeros((num_steps, num_workers, 256), dtype=torch.float32, device=device)
        
        self.step = 0
        self.full = False

    def add(self, state: torch.Tensor, mask: torch.Tensor, action: torch.Tensor, 
            reward: torch.Tensor, done: torch.Tensor, log_prob: torch.Tensor, h_state: torch.Tensor):
        if self.step >= self.num_steps:
            raise ValueError("RolloutBuffer is full, cannot add more transitions.")
            
        self.states[self.step].copy_(state)
        self.masks[self.step].copy_(mask)
        self.actions[self.step].copy_(action)
        self.rewards[self.step].copy_(reward)
        self.dones[self.step].copy_(done)
        self.log_probs[self.step].copy_(log_prob)
        self.hidden_states[self.step].copy_(h_state.squeeze(0))
        
        self.step += 1
        if self.step == self.num_steps:
            self.full = True

    def clear(self):
        self.step = 0
        self.full = False
