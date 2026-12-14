import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os

class PokerActorCritic(nn.Module):
    def __init__(self, numeric_dim=17, num_cards=7, action_dim=11, hidden_dim=256):
        super().__init__()
        
        # 0. Card Embedding Layer
        # 53 possible values: 0-51 for standard cards, 52 for 'no card' (padding)
        self.card_embedding = nn.Embedding(num_embeddings=53, embedding_dim=16)
        
        # 1. Feature Extractor (Shared between Actor and Critic)
        # numeric_dim + (num_cards * embedding_dim) = 17 + (7 * 16) = 129
        input_dim = numeric_dim + (num_cards * 16)
        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU()
        )

        # 2. Memory Core (GRU)
        self.gru = nn.GRU(input_size=128, hidden_size=hidden_dim, batch_first=True)

        # 3. Actor Head (Policy)
        # Outputs logits for the action distribution
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

        # 4. Critic Head (Value)
        # Outputs a single scalar estimating the expected return (V-value)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x, h, legal_mask=None):
        """
        x: (batch_size, seq_len, 24)
        h: (num_layers, batch_size, hidden_dim)
        legal_mask: (batch_size, seq_len, action_dim) boolean tensor
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)
            
        # Split inputs into numeric features and card IDs
        numeric_feats = x[:, :, :17]
        card_ids = x[:, :, 17:24].long()
        
        # Pass cards through embedding: (batch, seq, 7) -> (batch, seq, 7, 16)
        card_embeds = self.card_embedding(card_ids)
        # Flatten embeddings: (batch, seq, 7, 16) -> (batch, seq, 112)
        card_embeds = card_embeds.view(card_embeds.size(0), card_embeds.size(1), -1)
        
        # Concatenate: 17 + 112 = 129
        combined_features = torch.cat([numeric_feats, card_embeds], dim=-1)
            
        features = self.feature_net(combined_features)
        gru_out, new_h = self.gru(features, h)

        # Get raw action logits
        logits = self.actor(gru_out)
        
        # Apply action masking directly in the forward pass
        if legal_mask is not None:
            # Ensure mask matches logits shape
            if legal_mask.dim() == 2:
                legal_mask = legal_mask.unsqueeze(0)
            logits = logits.masked_fill(~legal_mask, -1e5)

        # Get state value
        value = self.critic(gru_out)

        return logits, value, new_h

    def evaluate_sequence(self, states, h_in, masks=None, dones=None):
        """
        Efficiently evaluates a sequence of states.
        Batches the dense networks (Feature Extractor, Actor, Critic) and only loops the GRU
        to properly handle hidden state resets at game boundaries.
        states: (seq_len, batch_size, input_dim)
        h_in: (1, batch_size, hidden_dim)
        masks: (seq_len, batch_size, action_dim) boolean tensor
        dones: (seq_len, batch_size) boolean tensor
        """
        seq_len, batch_size, _ = states.shape
        
        # 1. Batched Feature Extraction
        flat_states = states.view(seq_len * batch_size, -1)
        numeric_feats = flat_states[:, :17]
        card_ids = flat_states[:, 17:24].long()
        
        card_embeds = self.card_embedding(card_ids)
        card_embeds = card_embeds.view(card_embeds.size(0), -1) # flatten cards
        
        combined_features = torch.cat([numeric_feats, card_embeds], dim=-1)
        features = self.feature_net(combined_features) 
        
        # Reshape back to sequence format for GRU
        features = features.view(seq_len, batch_size, -1)
        
        # 2. Fast GRU Loop with Resets
        gru_outs = []
        h = h_in
        for t in range(seq_len):
            if t > 0 and dones is not None:
                reset_mask = 1.0 - dones[t-1].float().view(1, batch_size, 1)
                h = h * reset_mask
                
            # GRU expects (batch_size, seq_len=1, feature_dim)
            f_t = features[t].unsqueeze(1)
            out_t, h = self.gru(f_t, h)
            gru_outs.append(out_t.squeeze(1))
            
        gru_outs = torch.stack(gru_outs) # (seq_len, batch_size, hidden_dim)
        
        # 3. Batched Actor & Critic
        flat_gru_outs = gru_outs.view(seq_len * batch_size, -1)
        logits = self.actor(flat_gru_outs)
        values = self.critic(flat_gru_outs)
        
        # Reshape back to sequence
        logits = logits.view(seq_len, batch_size, -1)
        values = values.view(seq_len, batch_size, 1)
        
        if masks is not None:
            logits = logits.masked_fill(~masks, -1e5)
            
        return logits, values

    def save(self, file_name="ppo_model.pth"):
        model_folder_path = "./model"
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)
        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)


class PPOTrainer:
    def __init__(self, model, lr=3e-4, gamma=0.99, clip_ratio=0.2, value_coef=0.5, entropy_coef=0.01):
        self.model = model
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)
        
        # PPO Hyperparameters
        self.gamma = gamma
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = 0.5

    def train_ppo_epochs(self, rollout_buffer, next_value, next_done, n_epochs=4, mini_batch_size=None):
        """
        On-policy PPO training over fixed-size batched rollout tensors.
        """
        if getattr(rollout_buffer, 'step', 0) == 0:
            return None

        device = rollout_buffer.device
        num_steps = rollout_buffer.num_steps
        num_workers = rollout_buffer.num_workers

        # 1. Compute GAE and returns over the entire buffer once
        with torch.no_grad():
            advantages = torch.zeros((num_steps, num_workers), device=device)
            last_gae_lam = 0
            
            # states are (num_steps, num_workers, 121)
            # evaluate_sequence handles the loop and reset mask
            h_in = rollout_buffer.hidden_states[0].unsqueeze(0) # (1, num_workers, 256)
            
            logits_b, values_b = self.model.evaluate_sequence(
                states=rollout_buffer.states, 
                h_in=h_in, 
                masks=rollout_buffer.masks, 
                dones=rollout_buffer.dones
            )
            values = values_b.squeeze(-1) # (num_steps, num_workers)

            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    next_non_terminal = 1.0 - next_done.float()
                    next_val = next_value
                else:
                    next_non_terminal = 1.0 - rollout_buffer.dones[t].float()
                    next_val = values[t+1]
                    
                delta = rollout_buffer.rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
                advantages[t] = last_gae_lam = delta + self.gamma * 0.95 * next_non_terminal * last_gae_lam
                
            returns = advantages + values
            
            # Normalize advantages across the batch for stability
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_stats = {"total_loss": 0.0, "actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}
        n_updates = 0

        for _ in range(n_epochs):
            self.optimizer.zero_grad()
            
            # Forward pass on the whole sequence to get gradient-tracking logits & values
            logits, new_values_b = self.model.evaluate_sequence(
                states=rollout_buffer.states, 
                h_in=h_in, 
                masks=rollout_buffer.masks, 
                dones=rollout_buffer.dones
            )
            new_values = new_values_b.squeeze(-1) # (num_steps, num_workers)
            
            # logits is already (num_steps, num_workers, action_dim)
            logits = torch.nan_to_num(logits, nan=-1e5)
            
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs = dist.log_prob(rollout_buffer.actions) # (num_steps, num_workers)
            
            ratio = torch.exp(new_log_probs - rollout_buffer.log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages
            
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = F.mse_loss(new_values, returns)
            entropy = dist.entropy().mean()
            
            total_loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * entropy
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            
            total_stats["total_loss"] += total_loss.item()
            total_stats["actor_loss"] += actor_loss.item()
            total_stats["critic_loss"] += critic_loss.item()
            total_stats["entropy"] += entropy.item()
            n_updates += 1

        rollout_buffer.clear()
        return {k: v / n_updates for k, v in total_stats.items()}
