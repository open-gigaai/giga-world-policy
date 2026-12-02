"""Shifted flow schedule and masked Euler updates for action inference."""
import torch


def schedule(shift=5., steps=1000, device="cpu"):
    sigma = torch.linspace(1.,0.,steps+1,device=device)[:-1]
    sigma = shift*sigma/(1+(shift-1)*sigma)
    timestep = sigma*1000
    return timestep,sigma


def masked_flow_step(sample,velocity,sigma,sigma_next,initial_noise,active_mask):
    if (sample.shape!=velocity.shape or sample.shape!=initial_noise.shape
        or active_mask.dtype!=torch.bool or active_mask.shape!=(sample.shape[-1],)):
        raise ValueError("Invalid denoising shapes or task action mask")
    result=sample+velocity*(sigma_next-sigma)
    return torch.where(active_mask,result,initial_noise*float(sigma_next))
