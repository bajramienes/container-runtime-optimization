from .real_agents import HydraAgent,TDMPC2Agent,CoSTARAgent,DreamerV3Agent,BaselineAgent
def make_agent(name,cfg):
    n=name.lower()
    if n=="hydra": return HydraAgent(cfg)
    if n=="tdmpc2": return TDMPC2Agent(cfg)
    if n=="costar": return CoSTARAgent(cfg)
    if n=="dreamerv3": return DreamerV3Agent(cfg)
    if n=="baseline": return BaselineAgent(cfg)
    raise ValueError(name)
