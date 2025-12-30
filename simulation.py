import gymnasium as gym
import torch
from wrappers import * 
from tqc import *
from pystk2_gymnasium import AgentSpec,ConstantSizedObservations,PolarObservations
env_name = "supertuxkart/full-v0"

env = gym.make(env_name,render_mode='human',agent=AgentSpec(use_ai=False))
env = SkipCountdownWrapper(env,11)
env = RewardWrapper(env)
env = ConstantSizedObservations(env)
env = PolarObservations(env)
env = Minimal56EssentialObsWrapper(env)

agent = TQCRacingAgent(56,2,1,256,25,5)
agent.load_state_dict(torch.load('tqc_1000000.pt',map_location=torch.device('cpu'))['agent'])

obs,info = env.reset()

done = False
while not done:
    obs = torch.tensor(obs['continuous'])
    obs = obs.unsqueeze(0)
    action_to_take,_ = agent.get_action(obs,deterministic=True)
    flat_action  = action_to_take.squeeze(0)
    to_send = {
            'steer': flat_action[0],
            'acceleration': 1.0,
            'brake': flat_action[2],
            'drift': 0,
            'fire': 0,
            'nitro': 1,
            'rescue': 0
            }
    obs,_,terminated,truncated,info = env.step(to_send)
    done = terminated or truncated


