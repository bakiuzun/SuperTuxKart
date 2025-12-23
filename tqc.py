"""
Complete TQC Implementation for SuperTuxKart Racing
Truncated Quantile Critics with BC Initialization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque
import random
from copy import deepcopy
import gymnasium as gym
from pystk2_gymnasium import AgentSpec
from pystk2_gymnasium import FlattenerWrapper,ConstantSizedObservations,PolarObservations
from wrappers import *
from torch.utils.tensorboard import SummaryWriter
import gymnasium as gym
import numpy as np
import os 
from collections import defaultdict
import math
import json
import os
from datetime import datetime
from pathlib import Path


# ============================================================================
# REPLAY BUFFER
# ============================================================================

class ReplayBuffer:
    """
    Experience replay buffer for off-policy learning.
    """
    
    def __init__(self, capacity=1_000_000):
        self.buffer = deque(maxlen=capacity)
    
    def add(self, obs, action, reward, next_obs, done):
        """Add transition to buffer."""
        self.buffer.append([obs, action, reward, next_obs, done])
    
    def add_batch(self, obs_batch, action_batch, reward_batch, next_obs_batch, done_batch):
        """Add multiple transitions at once (for BC data)."""
        for i in range(len(obs_batch)):
            # ✅ Convertir proprement en types Python natifs
            obs_i = obs_batch[i] if isinstance(obs_batch[i], torch.Tensor) else torch.tensor(obs_batch[i], dtype=torch.float32)
            action_i = action_batch[i] if isinstance(action_batch[i], torch.Tensor) else torch.tensor(action_batch[i], dtype=torch.float32)
            
            # ✅ IMPORTANT: Convertir reward et done en float/bool Python natif
            if isinstance(reward_batch[i], (torch.Tensor, np.ndarray)):
                reward_i = float(reward_batch[i].item() if hasattr(reward_batch[i], 'item') else reward_batch[i])
            else:
                reward_i = float(reward_batch[i])
            
            if isinstance(next_obs_batch[i], torch.Tensor):
                next_obs_i = next_obs_batch[i]
            else:
                next_obs_i = torch.tensor(next_obs_batch[i], dtype=torch.float32)
            
            if isinstance(done_batch[i], (torch.Tensor, np.ndarray)):
                done_i = float(done_batch[i].item() if hasattr(done_batch[i], 'item') else done_batch[i])
            else:
                done_i = float(done_batch[i])
            
            self.add(obs_i.to(device), action_i.to(device), reward_i, next_obs_i.to(device), done_i)
    
    def sample(self, batch_size):
        """Sample random batch."""
        batch = random.sample(self.buffer, batch_size) #CHECKHERE
        
        obs, actions, rewards, next_obs, dones = zip(*batch)
       
        return (
            torch.stack(obs).to(device).float(),
            torch.stack(actions).to(device).float(),
            torch.tensor(rewards).to(device).unsqueeze(1).float(),
            torch.stack(next_obs).to(device).float(),
            torch.tensor(dones,dtype=torch.float32).to(device).unsqueeze(1)
        )
    
    def __len__(self):
        return len(self.buffer)


# ============================================================================
# TQC AGENT
# ============================================================================

class TQCRacingAgent(nn.Module):
    """
    TQC (Truncated Quantile Critics) for racing with continuous + discrete actions.
    """
    
    def __init__(self, obs_dim, continuous_dim=1, discrete_dim=6, 
                 hidden_dim=64, n_quantiles=25, n_critics=5):
        super().__init__()
        
        self.obs_dim = obs_dim
        self.continuous_dim = continuous_dim
        self.discrete_dim = discrete_dim
        self.n_quantiles = n_quantiles
        self.n_critics = n_critics
        
        # ===== ACTOR NETWORK =====
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Continuous actions (steering)
        self.continuous_mean = nn.Linear(hidden_dim, continuous_dim)
        self.continuous_log_std = nn.Linear(hidden_dim, continuous_dim)
        
        # Discrete actions (brake, nitro, rescue, drift, fire, acceleration)
        self.discrete_logits = nn.Linear(hidden_dim, discrete_dim)
        
        # ===== QUANTILE CRITICS =====
        self.critics = nn.ModuleList([
            nn.Sequential(
                nn.Linear(obs_dim + continuous_dim + discrete_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_quantiles)
            )
            for _ in range(n_critics)
        ])
        
    def prepare_to_send_actions(self,flat_action_tensor):
        # Convert to numpy if it's a tensor
        if isinstance(flat_action_tensor, torch.Tensor):
            flat_action = flat_action_tensor.cpu().numpy()
        else:
            flat_action = flat_action_tensor
        
       
        # Extract components
        # THE FLAT ACTION WILL CONTAIN {'acceleration','steer', 'brake', 'drift', 'nitro', 'rescue'}
        # FIRE WONT BE HERE THOUGHH
        #{'acceleration','steer', 'brake', 'drift', 'fire', 'nitro', 'rescue'}
        to_send = {
            'steer': flat_action[:,0:1],
            'acceleration': flat_action[:,1:2],
            'brake': flat_action[:,2:3],
            'drift': np.zeros((len(flat_action),1)),
            'fire': np.ones((len(flat_action),1)),
            'nitro': np.ones((len(flat_action),1)),
            'rescue': np.zeros((len(flat_action),1))
        }
        return to_send
        
    
    def get_action(self, obs, deterministic=False):
        with torch.no_grad():
            features = self.encoder(obs)

            mean = self.continuous_mean(features)          # (B,2)
            log_std = self.continuous_log_std(features)    # (B,2)
            log_std = torch.clamp(log_std, -20, 2)
            std = log_std.exp()

            # --- sample pre-squash ---
            if deterministic:
                u = mean
            else:
                dist = torch.distributions.Normal(mean, std)
                u = dist.rsample()

            # split dims
            u_steer = u[:, :1]
            u_accel = u[:, 1:2]

            # squash per-dim
            steer = torch.tanh(u_steer)          # [-1,1]
            accel = torch.sigmoid(u_accel)       # [0,1]
            continuous_action = torch.cat([steer, accel], dim=1)

            # --- log prob for continuous ---
            if deterministic:
                log_prob_continuous = None
            else:
                # base log prob in u-space
                logp_u = dist.log_prob(u)  # (B,2)

                # tanh correction for steer
                # steer = tanh(u_steer) => d/du = 1 - steer^2
                corr_steer = torch.log(1 - steer.pow(2) + 1e-6)

                # sigmoid correction for accel
                # accel = sigmoid(u_accel) => d/du = accel*(1-accel)
                corr_accel = torch.log(accel * (1 - accel) + 1e-6)

                # total correction (sum over dims)
                log_prob_continuous = (logp_u[:, :1] - corr_steer) + (logp_u[:, 1:2] - corr_accel)
                # shape (B,1)

            # --- discrete part ---
            discrete_logits = self.discrete_logits(features)

            if deterministic:
                discrete_action = (torch.sigmoid(discrete_logits) > 0.5).float()
                log_prob_discrete = None
            else:
                probs = torch.sigmoid(discrete_logits)
                discrete_action = torch.bernoulli(probs)
                log_prob_discrete = (
                    discrete_action * torch.log(probs + 1e-8) +
                    (1 - discrete_action) * torch.log(1 - probs + 1e-8)
                ).sum(dim=-1, keepdim=True)

            action = torch.cat([continuous_action, discrete_action], dim=-1)

            if deterministic:
                log_prob = None
            else:
                log_prob = log_prob_continuous + log_prob_discrete

            return action, log_prob
    
    def get_action_and_log_prob(self, obs):
        """
        Get action and log probability for training (with gradients).
        steer: tanh -> [-1, 1]
        accel: sigmoid -> [0, 1]
        """
        features = self.encoder(obs)

        # === CONTINUOUS ACTIONS ===
        mean = self.continuous_mean(features)          # (B, 2)
        log_std = self.continuous_log_std(features)    # (B, 2)
        log_std = torch.clamp(log_std, -20, 2)
        std = log_std.exp()

        normal = torch.distributions.Normal(mean, std)
        u = normal.rsample()  # pre-squash (B, 2)

        u_steer = u[:, :1]
        u_accel = u[:, 1:2]

        steer = torch.tanh(u_steer)        # [-1,1]
        accel = torch.sigmoid(u_accel)     # [0,1]
        continuous_action = torch.cat([steer, accel], dim=1)

        # base log prob in u-space
        logp_u = normal.log_prob(u)  # (B,2)

        # Jacobian corrections
        corr_steer = torch.log(1.0 - steer.pow(2) + 1e-6)                 # tanh'
        corr_accel = torch.log(accel * (1.0 - accel) + 1e-6)              # sigmoid'

        # log prob in action space (sum dims, keepdim)
        log_prob_continuous = (logp_u[:, :1] - corr_steer) + (logp_u[:, 1:2] - corr_accel)  # (B,1)

        # === DISCRETE ACTIONS ===
        discrete_logits = self.discrete_logits(features)
        discrete_probs = torch.sigmoid(discrete_logits)
        discrete_action = torch.bernoulli(discrete_probs)

        log_prob_discrete = (
            discrete_action * torch.log(discrete_probs + 1e-8) +
            (1.0 - discrete_action) * torch.log(1.0 - discrete_probs + 1e-8)
        ).sum(dim=-1, keepdim=True)

        # Combine
        action = torch.cat([continuous_action, discrete_action], dim=-1)
        log_prob = log_prob_continuous + log_prob_discrete

        return action, log_prob

        
    def get_quantile_values(self, obs, action):
        """
        Get quantile estimates from all critics.
        
        Returns:
            quantiles: (batch, n_critics, n_quantiles)
        """
        obs_action = torch.cat([obs, action], dim=-1)
        
        # Get quantiles from all critics
        quantiles = torch.stack([critic(obs_action) for critic in self.critics], dim=1)
        
        return quantiles


# ============================================================================
# TQC TRAINER
# ============================================================================

class TQCTrainer:
    """
    Complete TQC training algorithm with BC initialization.
    """
    
    def __init__(self, agent, device='cuda', config=None):
        self.device = device
        self.agent = agent.to(device)
        
        # Default config
        default_config = {
            'lr_actor': 3e-4,
            'lr_critic': 3e-4,
            'gamma': 0.99,
            'tau': 0.005,
            'alpha': 0.2,  # Entropy coefficient
            'auto_entropy': True,
            'batch_size': 256,
            'top_quantiles_to_drop': 2,
            'target_entropy': None  # Will be set automatically
        }
        
        # Merge with provided config
        if config is not None:
            default_config.update(config)
        self.config = default_config
        
        # Create target network
        self.target_agent = deepcopy(agent).to(device)
        for param in self.target_agent.parameters():
            param.requires_grad = False
        
        # Optimizers
        self.actor_optimizer = optim.Adam(
            list(agent.encoder.parameters()) + 
            list(agent.continuous_mean.parameters()) +
            list(agent.continuous_log_std.parameters()) +
            list(agent.discrete_logits.parameters()),
            lr=config['lr_actor']
        )
        
        self.critic_optimizer = optim.Adam(
            agent.critics.parameters(),
            lr=config['lr_critic']
        )
        
        # Automatic entropy tuning
        if config['auto_entropy']:
            self.target_entropy = -(agent.continuous_dim + agent.discrete_dim)
            self.log_alpha = torch.tensor(
                math.log(self.config['alpha_init']),  # log(0.2) ≈ -1.6
                requires_grad=True, 
                device=device
            )
            #self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=config['lr_alpha'])
            self.alpha = self.log_alpha.exp()
        else:
            self.alpha = torch.tensor(config['alpha']).to(device)
        
        # Stats tracking
        self.critic_losses = []
        self.actor_losses = []
        self.alpha_losses = []
        self.q_values = []
    
    def update_critics(self, batch):
        """
        Update quantile critics using Huber quantile regression loss.
        """
        obs, actions, rewards, next_obs, dones = [b.to(self.device) for b in batch]
        
        # Current quantile values
        current_quantiles = self.agent.get_quantile_values(obs, actions)
        # Shape: (batch, n_critics, n_quantiles)
        
        # Compute target quantile values
        with torch.no_grad():
            # Sample actions from current policy for next state
            next_actions, next_log_probs = self.agent.get_action(next_obs)
            
            # Get target quantiles
            target_quantiles = self.target_agent.get_quantile_values(next_obs, next_actions)
            # Shape: (batch, n_critics, n_quantiles)
            
            # Flatten critics dimension for truncation
            target_quantiles = target_quantiles.view(obs.shape[0], -1)
            # Shape: (batch, n_critics * n_quantiles)
            
            # Sort and truncate (drop top quantiles to reduce overestimation)
            sorted_quantiles, _ = torch.sort(target_quantiles, dim=1)
            n_drop = self.config['top_quantiles_to_drop'] * self.agent.n_quantiles
            truncated_quantiles = sorted_quantiles[:, :sorted_quantiles.shape[1] - n_drop]

            # ✅ FIX: Squeeze les dimensions inutiles
            rewards = rewards.squeeze()  # (256, 1, 1) → (256,)
            dones = dones.squeeze()      # (256, 1, 1) → (256,)
            
            # Puis reshape proprement en (256, 1)
            if rewards.dim() == 1:
                rewards = rewards.unsqueeze(1)
            if dones.dim() == 1:
                dones = dones.unsqueeze(1)
            # Compute target
            
            target = rewards + (1 - dones) * self.config['gamma'] * (
                truncated_quantiles - self.alpha * next_log_probs
            )

            # CLIPPING
            target = torch.clamp(
                target, 
                self.config['q_clip_min'],  # -100
                self.config['q_clip_max']   # +100
            )
            # Shape: (batch, n_critics * n_quantiles - n_drop)
        
        # Compute Huber quantile regression loss
        critic_loss = 0
        
        # Define quantile fractions
        tau = torch.arange(
            0.5 / self.agent.n_quantiles, 
            1.0, 
            1.0 / self.agent.n_quantiles
        ).to(self.device)
        tau = tau.view(1, -1, 1)  # (1, n_quantiles, 1)
        
        for i in range(self.agent.n_critics):
            quantiles = current_quantiles[:, i, :]  # (batch, n_quantiles)
            
            # Expand for broadcasting
            quantiles_exp = quantiles.unsqueeze(-1)  # (batch, n_quantiles, 1)
            target_exp = target.unsqueeze(1)         # (batch, 1, n_targets)
            
            # TD error
            
            td_error = target_exp - quantiles_exp  # (batch, n_quantiles, n_targets)
            
            # Huber loss (manual computation to avoid broadcasting warning)
            abs_td_error = torch.abs(td_error)
            huber_loss = torch.where(
                abs_td_error <= 1.0,
                0.5 * td_error ** 2,
                abs_td_error - 0.5
            )  # (batch, n_quantiles, n_targets)
            
            # Quantile regression loss with asymmetric weighting
            quantile_loss = torch.abs(tau - (td_error < 0).float()) * huber_loss
            # Shape: (batch, n_quantiles, n_targets)
            
            critic_loss += quantile_loss.mean()
        
        # Optimize critics
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.critics.parameters(), 1.0)
        self.critic_optimizer.step()
        
        self.critic_losses.append(critic_loss.item())
        
        return critic_loss.item()
    
    def update_actor(self, batch):
        """
        Update actor to maximize Q-values and entropy.
        """
        obs = batch[0].to(self.device)
        
        # Sample actions from current policy
        actions, log_probs = self.agent.get_action_and_log_prob(obs)
        
        # Get Q-values
        quantiles = self.agent.get_quantile_values(obs, actions)
        q_values = quantiles.mean(dim=(1, 2), keepdim=True)  # Mean over critics and quantiles
        
        # Actor loss: maximize Q-value - alpha * entropy
        actor_loss = (self.alpha.detach() * log_probs - q_values).mean()
        
        # Optimize actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.agent.encoder.parameters()) + 
            list(self.agent.continuous_mean.parameters()) +
            list(self.agent.continuous_log_std.parameters()) +
            list(self.agent.discrete_logits.parameters()),
            1.0
        )
        self.actor_optimizer.step()
        
        self.actor_losses.append(actor_loss.item())
        self.q_values.append(q_values.mean().item())
        
        # Update alpha (temperature)
        if self.config['auto_entropy']:
            alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            
            with torch.no_grad():
                self.log_alpha.clamp_(
                    math.log(self.config['alpha_min']),  # log(0.01) = -4.6
                    math.log(self.config['alpha_max'])   # log(1.0) = 0
                )
            self.alpha = self.log_alpha.exp()
            self.alpha_losses.append(alpha_loss.item())
        
        return actor_loss.item()
    
    def update_target_networks(self):
        """
        Soft update of target networks (Polyak averaging).
        """
        tau = self.config['tau']
        
        for param, target_param in zip(self.agent.critics.parameters(), 
                                       self.target_agent.critics.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
    
    def update_actor_bc(self, batch):
        """
        BC avec NLL (Negative Log Likelihood) CORRECTEMENT géré pour Tanh.
        On inverse l'action de l'expert (arctanh) pour comparer des Gaussiennes pures.
        """
        obs, expert_actions = batch[0].to(self.device), batch[1].to(self.device)
        
        # 1. Séparer les targets
        expert_continuous = expert_actions[:, 0:2] # Steer (entre -1 et 1)
        expert_discrete = expert_actions[:, 2:3]
        
        # 2. Forward pass MANUEL (On n'utilise PAS get_action_deterministic)
        # On veut les valeurs brutes avant la tanh
        
        features = self.agent.encoder(obs)
        
        # --- PARTIE CONTINUE (NLL avec transformation) ---
        mean = self.agent.continuous_mean(features)      # Valeur brute (-inf, +inf)
        log_std = self.agent.continuous_log_std(features)
        
        log_std = torch.clamp(log_std, -20, 2) 
        std = log_std.exp()
        
        expert_continuous_clipped = torch.clamp(expert_continuous, -0.9999, 0.9999)
        expert_unbounded = torch.atanh(expert_continuous_clipped)
        
        dist = torch.distributions.Normal(mean, std)
        
        # On calcule la log-probabilité que notre Gaussienne génère l'action "unbounded" de l'expert
        log_prob = dist.log_prob(expert_unbounded).sum(dim=-1, keepdim=True)
        
        
        continuous_loss = -log_prob.mean()
        
        # --- PARTIE DISCRETE (BCE) ---
        discrete_logits = self.agent.discrete_logits(features)
        discrete_loss = F.binary_cross_entropy_with_logits(
            discrete_logits, 
            expert_discrete
        )
        
        # --- TOTAL ---
        bc_loss = continuous_loss + discrete_loss
        
        self.actor_optimizer.zero_grad()
        bc_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.parameters(), 1.0)
        self.actor_optimizer.step()
        
        return bc_loss.item()

    def train_step(self, batch):
        """
        Single training step (update critics and actor).
        """
        # Update critics
        critic_loss = self.update_critics(batch)
        
        # Update actor
        actor_loss = self.update_actor(batch)
        
        # Update target networks
        self.update_target_networks()
        
        return {
            'critic_loss': critic_loss,
            'actor_loss': actor_loss,
            'alpha': self.alpha.item() if isinstance(self.alpha, torch.Tensor) else self.alpha,
            'q_value': self.q_values[-1] if self.q_values else 0
        }

def load_bc_demonstrations(bc_data_path, max_samples=None):
    obs_list = []
    action_list = []
    reward_list = []
    next_obs_list = []
    done_list = []
    
    # Load all npz files
    if os.path.isdir(bc_data_path):
        files = sorted([os.path.join(bc_data_path, f) for f in os.listdir(bc_data_path) if f.endswith('.npz')])
    else:
        files = [bc_data_path]
    
    print(f"Found {len(files)} chunk files")
    
    for file_idx, file in enumerate(files):
        data = np.load(file)
        
        obs = data['obs']   # Shape: (N, 21)
        actions = data['action']      # Shape: (N, 6)
        rewards = data['reward']      # Shape: (N, 1)
        dones = data['done']          # Shape: (N, 1)
        
        actions = actions[:,:3]
        # Create transitions (sequential data)
        for i in range(len(obs) - 1):
         
            # Skip si c'est la fin d'un épisode (next_obs serait d'un autre épisode)
            if dones[i] == 1:
                continue
            
            obs_list.append(obs[i])
            action_list.append(actions[i])
            reward_list.append(rewards[i])
            next_obs_list.append(obs[i + 1])
            done_list.append(dones[i])
            
            if max_samples and len(obs_list) >= max_samples:
                break
        
        if max_samples and len(obs_list) >= max_samples:
            break
    
    print(f"\n✅ Loaded {len(obs_list):,} BC transitions")
    print(f"   Obs shape: {obs_list[0].shape}")
    print(f"   Action shape: {action_list[0].shape}")
    
    return (
        np.array(obs_list, dtype=np.float32),
        np.array(action_list, dtype=np.float32),
        np.array(reward_list, dtype=np.float32),
        np.array(next_obs_list, dtype=np.float32),
        np.array(done_list, dtype=np.float32)
    )

def initialize_with_bc(agent, trainer, bc_data_path, replay_buffer, 
                       n_pretrain_steps=10000, device='cuda', max_samples=10000000):
    """
    Initialize TQC agent with BC demonstrations.
    """
    print("=" * 80)
    print("INITIALIZING TQC WITH BC DEMONSTRATIONS")
    print("=" * 80)
    
    # Load BC data
    print("\n1. Loading BC demonstrations...")
    obs, actions, rewards, next_obs, dones = load_bc_demonstrations(
        bc_data_path, 
        max_samples=max_samples,
    )
    print(f"   Loaded {len(obs):,} transitions")
    
    # Add to replay buffer
    print("\n2. Filling replay buffer...")
    
    replay_buffer.add_batch(
        torch.tensor(obs, dtype=torch.float32).to(device),
        torch.tensor(actions, dtype=torch.float32).to(device),
        rewards,
        torch.tensor(next_obs, dtype=torch.float32).to(device),
        dones
    )
    print(f"   Buffer size: {len(replay_buffer):,}")
    
    # Pre-train actor with BC
    print(f"\n3. Pre-training actor for {n_pretrain_steps} steps...")
    for step in range(n_pretrain_steps):
        batch = replay_buffer.sample(trainer.config['batch_size'])
        batch = [batch[0].to(device), batch[1].to(device)]
        
        actor_loss = trainer.update_actor_bc(batch)
        
        if (step + 1) % 1000 == 0:
            print(f"   Step {step + 1}/{n_pretrain_steps} - Actor Loss: {actor_loss:.4f}")

    print("\n✅ BC initialization complete!")
    print("=" * 80)

def prepare_obs(obs):
    """Prepare observation for the agent."""
    if isinstance(obs, dict):
        return torch.tensor(obs['continuous'], dtype=torch.float32)
    else:
        return torch.tensor(obs, dtype=torch.float32)


import torch
from pathlib import Path

SAVE_DIR = Path("checkpoints")
SAVE_DIR.mkdir(exist_ok=True)

def save_ckpt(path, step, agent):
    torch.save({
        "step": step,
        "agent": agent.state_dict(),
    }, path)

def action_dict_to_tensor(action_dict, num_envs):
    """Convertit action dict → tensor pour replay buffer."""
    return torch.tensor(np.concatenate([
        action_dict['steer'],                          # (num_envs, 1)
        action_dict['acceleration'],                   # (num_envs, 1)
        action_dict['brake'].reshape(num_envs, 1),     # (num_envs, 1)
        #action_dict['drift'].reshape(num_envs, 1),     # (num_envs, 1)
        #action_dict['nitro'].reshape(num_envs, 1),     # (num_envs, 1)
        #action_dict['rescue'].reshape(num_envs, 1),    # (num_envs, 1)
    ], axis=1).astype(np.float32))  # Shape: (num_envs, 7)

def train_tqc(env, agent, trainer, replay_buffer, config,log_dir):
    """
    Main TQC training loop with proper global step tracking for vectorized envs.
    """
    writer = SummaryWriter(log_dir=log_dir) # <-- AJOUTÉ
    print("\n" + "="*80)
    print("STARTING TQC TRAINING")
    print("="*80)
    
    total_timesteps = config['total_timesteps']
    learning_starts = config['learning_starts']
    batch_size = config['batch_size']
    
    obs, info = env.reset()
    
    is_vectorized = True
    n_envs = obs['continuous'].shape[0] if is_vectorized else 1
    
    print(f"Environment: Vectorized ({n_envs} envs)")
    print(f"Total timesteps: {total_timesteps:,} (≈ {total_timesteps // n_envs:,} iterations)")
    
    # Episode tracking for each environment
    episode_rewards = np.zeros(n_envs)
    episode_lengths = np.zeros(n_envs, dtype=int)
    episode_num = 0
    
    # Track recent episode statistics
    recent_episode_rewards = deque(maxlen=100)
    recent_episode_lengths = deque(maxlen=100)

    recent_distance_down_track = deque(maxlen=100)
    
    global_steps = 0
    iteration = 0
    
    action_stats_buffer = defaultdict(list)
    
    # Continue until we reach total_timesteps in global steps
    while global_steps < total_timesteps:
        
        iteration += 1
        
        # Select action
        obs_tensor = prepare_obs(obs).to(device)

        if global_steps < learning_starts:
            # Random exploration
            action = env.action_space.sample()
            action_for_replay = action_dict_to_tensor(action,n_envs)
        else:
            # Policy action
            action, _ = agent.get_action(obs_tensor, deterministic=False)
            action_for_replay = action.detach()
            action = agent.prepare_to_send_actions(action)

        # Environment step
        next_obs, reward, terminated, truncated, info = env.step(action)
        
        done = np.logical_or(terminated, truncated)
        # Store transitions for all envs
        prepared_next_obs = prepare_obs(next_obs)
        for i in range(n_envs):
            replay_buffer.add(
                obs_tensor[i].to(device), 
                action_for_replay[i].to(device), 
                reward[i], 
                prepared_next_obs[i].to(device), 
                done[i]
            )
            
            for key, value in action.items():
                if isinstance(value, np.ndarray):
                    action_stats_buffer[key].append(np.mean(value))

            # Track episode completion
            episode_rewards[i] += reward[i]
            episode_lengths[i] += 1
            
            if done[i]:
                recent_episode_rewards.append(episode_rewards[i])
                recent_episode_lengths.append(episode_lengths[i])
                recent_distance_down_track.append(info['distance_down_track'][i]) #TODOOOOOO
                
                # Print every N episodes or less frequently with many envs
                if episode_num % max(1, n_envs // 10) == 0:
                    avg_reward = np.mean(recent_episode_rewards) if recent_episode_rewards else 0
                    avg_length = np.mean(recent_episode_lengths) if recent_episode_lengths else 0
                    avg_distance_track = np.mean(recent_distance_down_track) if recent_distance_down_track else 0
                    print(
                        f"Episode {episode_num} | Global Steps: {global_steps:,} | "
                        f"Reward: {episode_rewards[i]:.2f} | "
                        f"Avg(100): {avg_reward:.2f} | "
                        f"Length: {episode_lengths[i]} |"
                        f"Avg Distance Track: {avg_distance_track}"
                    )
                    writer.add_scalar("Rollout/Reward", avg_reward, global_steps) # <-- LOG
                    writer.add_scalar("Rollout/Length", avg_length, global_steps) # <-- LOG
                    print(f"Step {global_steps} | Reward: {avg_reward:.2f}")

                episode_rewards[i] = 0
                episode_lengths[i] = 0
                episode_num += 1
        
        # Update global step counter
        global_steps += n_envs
        
        obs = next_obs

         # Tous les 1000 steps
        if global_steps % 1000 == 0 and global_steps > 0:
            sample_batch = replay_buffer.sample(min(256, len(replay_buffer)))
            _, _, rewards_check, _, _ = sample_batch
            print(f"Buffer rewards: min={rewards_check.min():.2f}, max={rewards_check.max():.2f}, mean={rewards_check.mean():.2f}")
            

        # Training step (do multiple updates per iteration with vectorized envs)
        if global_steps >= learning_starts and len(replay_buffer) >= batch_size:
            # Do gradient updates proportional to number of envs
            #n_updates = max(1, n_envs // 10)  # Adjust this ratio as needed
            for _ in range(config['gradient_updates_per_step']):
                batch = replay_buffer.sample(batch_size)
                stats = trainer.train_step(batch)
        
        # Logging every 10k global steps

        if global_steps % 100000 < n_envs and global_steps > 0:
            # SAVE MODEL 
            save_ckpt(
                f"checkpoints/tqc_{log_dir.split('/')[1]}_{global_steps}.pt",
                global_steps,
                agent
                # ex: "rng": torch.get_rng_state(), "best": best_reward, etc.
            )
            print("MODEL SAVED")
        if global_steps % 10000 < n_envs and global_steps > 0:



            writer.add_scalar("Train/CriticLoss", stats['critic_loss'], global_steps)
            writer.add_scalar("Train/ActorLoss", stats['actor_loss'], global_steps)
            writer.add_scalar("Train/QValue", stats['q_value'], global_steps)
            writer.add_scalar("Train/Alpha", trainer.alpha.item(), global_steps)

            print(f"\n{'='*60}")
            print(f"Global Steps: {global_steps:,} / {total_timesteps:,}")
            print(f"Iteration: {iteration:,}")
            print(f"Episodes Completed: {episode_num}")
            print(f"Buffer Size: {len(replay_buffer):,}")
            
            if global_steps >= learning_starts and trainer.critic_losses:
                print(f"\nTraining Metrics:")
                print(f"  Critic Loss:  {np.mean(trainer.critic_losses[-100:]):.4f}")
                print(f"  Actor Loss:   {np.mean(trainer.actor_losses[-100:]):.4f}")
                print(f"  Alpha:        {trainer.alpha.item() if isinstance(trainer.alpha, torch.Tensor) else trainer.alpha:.4f}")
                print(f"  Avg Q-value:  {np.mean(trainer.q_values[-100:]):.2f}")
            
            if recent_episode_rewards:
                print(f"\nEpisode Metrics (last 100):")
                print(f"  Avg Reward:   {np.mean(recent_episode_rewards):.2f}")
                print(f"  Avg Length:   {np.mean(recent_episode_lengths):.1f}")
                print(f"  Max Reward:   {np.max(recent_episode_rewards):.2f}")
                print(f"  Min Reward:   {np.min(recent_episode_rewards):.2f}")


            for key, val_list in action_stats_buffer.items():
                if len(val_list) > 0:
                    avg_val = np.mean(val_list)
                    print(f"  👉 {key.ljust(15)} : {avg_val:.4f}")
                    # Log dans Tensorboard aussi c'est utile
                  

            print(f"{'='*60}\n")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print(f"Total Episodes: {episode_num}")
    print(f"Total Global Steps: {global_steps:,}")
    print("="*80)

def make_env(env_id, gamma):
    def thunk():
       
        env = gym.make(env_id,agent=AgentSpec(use_ai=False),render_mode=None,num_kart=2,difficulty=0,max_episode_steps=1500)
        env = SkipCountdownWrapper(env,10)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = RewardWrapper(env)
        env = ConstantSizedObservations(env)
        env = PolarObservations(env)
        env = Minimal56EssentialObsWrapper(env)
        
        return env

    return thunk


def save_training_config(logdir: str, config: dict, network_config: dict = None, 
                         env_config: dict = None, extra_info: dict = None):
    # Create logdir if it doesn't exist
    Path(logdir).mkdir(parents=True, exist_ok=True)
    
  
    full_config = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "run_name": os.path.basename(logdir),
            "logdir": logdir,
        },
        "training": config,
    }
    
    if network_config:
        full_config["network"] = network_config
    
    if env_config:
        full_config["environment"] = env_config
        
    if extra_info:
        full_config["extra"] = extra_info
    
    # Save to JSON
    config_path = os.path.join(logdir, "config.json")
    with open(config_path, 'w') as f:
        json.dump(full_config, f, indent=2, default=str)
    
    print(f"=" * 60)
    print(f"Configuration saved to: {config_path}")
    print(f"=" * 60)
    
    return config_path

def load_training_config(config_path: str) -> dict:
    """Load a previously saved configuration."""
    with open(config_path, 'r') as f:
        return json.load(f)

def print_config(config: dict, title: str = "Training Configuration"):
    """Pretty print configuration."""
    print(f"\n{'=' * 60}")
    print(f" {title}")
    print(f"{'=' * 60}")
    
    def print_dict(d, indent=0):
        for key, value in d.items():
            if isinstance(value, dict):
                print(f"{'  ' * indent}{key}:")
                print_dict(value, indent + 1)
            else:
                print(f"{'  ' * indent}{key}: {value}")
    
    print_dict(config)
    print(f"{'=' * 60}\n")

if __name__ == "__main__":
    # Configuration
    logdir = "runs/TQC1"
    config = {
        'lr_actor': 3e-4,        
        'lr_critic': 1e-4,
        'lr_alpha': 1e-5,
        'gamma': 0.995,
        'tau': 0.005,
        'alpha_init': 0.2,       
        'auto_entropy': True,     
        'alpha_min': 0.01,        
        'alpha_max': 1.0,         
        'target_entropy_scale': 1., 
        'batch_size': 256,
        'top_quantiles_to_drop': 2,
        'num_envs': 8,
        'q_clip_min': -100,       
        'q_clip_max': 100,        
        'learning_starts': 10_000, 
        'total_timesteps': 5_000_000,  
        'gradient_updates_per_step': 1,
        'eval_freq': 50000,  
        'save_freq': 100000, 
    }

    network_config = {
        'hidden_dim': 256,
        'n_hidden_layers': 2,
        'activation': 'relu',
        'layer_norm': True,
    }
    
    env_config = {
        'num_envs': 1,
        'obs_dim': 56,
    }
    
    extra_info = {
        'note': 'DAGGER STYLE WITH MY ORIGINAL REWARD'
       
    }
    
    # Save configuration
    config_path = save_training_config(
        logdir=logdir,
        config=config,
        network_config=network_config,
        env_config=env_config,
        extra_info=extra_info
    )
    
    # Print for verification
    full_config = load_training_config(config_path)
    print_config(full_config)


    # Create agent
    obs_dim = env_config['obs_dim']  # Your observation dimension
    agent = TQCRacingAgent(
        obs_dim=obs_dim,
        continuous_dim=2,  # Steering, Acceleration
        discrete_dim=1,    # brake, drift, 
        hidden_dim=256,
        n_quantiles=25,
        n_critics=5
    )
    state_dict = torch.load("/users/Etu1/21400271/checkpoints/tqc_LAST_DAGGER_1000000.pt")
    agent.load_state_dict(state_dict['agent'])

    # Create trainer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer = TQCTrainer(agent, device=device, config=config)
    
    # Create replay buffer
    replay_buffer = ReplayBuffer(capacity=1_000_000)
  
    initialize_with_bc(
         agent, trainer, 
         bc_data_path='data_for_finetune/',
         replay_buffer=replay_buffer,
         n_pretrain_steps=10000,
         device=device
    )
    
    

    # define env 
    env = gym.vector.SyncVectorEnv(
        [make_env("supertuxkart/full-v0", config['gamma']) for i in range(config['num_envs'])]
    )

    # Train
    train_tqc(env, agent, trainer, replay_buffer, config,log_dir=logdir)
    
