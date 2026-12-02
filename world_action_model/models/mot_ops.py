"""GWP06 MoT operations shared by training and action inference."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6, *, single_cast=False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps
        self.single_cast = single_cast

    def forward(self, x):
        # Video RMSNorm shares one FP32 cast node; the action implementation
        # has two. In BF16 their backward rounding differs.
        if self.single_cast:
            value = x.float()
            return (value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def configure_modules(model, action_dim, text_dim, action_width, video_width, eps):
    model.state_encoder = nn.Linear(action_dim, text_dim)
    model.action_encoder = nn.Linear(action_dim, action_width)
    model.action_decoder = nn.Linear(action_width, action_dim)
    # Rotary phases are computed explicitly; discard unused constructor buffers,
    # which would otherwise remain on meta after strict assign=True loading.
    for name in ("rope", "action_rope"):
        if hasattr(model, name):
            delattr(model, name)
    del model.action_norm_out
    del model.action_scale_shift_table
    model.norm_out = nn.LayerNorm(video_width, eps=eps, elementwise_affine=False)
    for block in model.blocks:
        for expert, width in ((block.action_expert, action_width), (block.visual_expert, video_width)):
            expert.norm1 = nn.LayerNorm(width, eps=eps, elementwise_affine=False)
            expert.norm3 = nn.LayerNorm(width, eps=eps, elementwise_affine=False)
            expert.norm2 = nn.LayerNorm(width, eps=eps)
            for attn in (expert.attn1, expert.attn2):
                attn.norm_q = RMSNorm(video_width, eps, single_cast=expert is block.visual_expert)
                attn.norm_k = RMSNorm(video_width, eps, single_cast=expert is block.visual_expert)


def sinusoid(t, width):
    # Compute phases in float64, then cast exactly once, as in the reference.
    freqs = torch.pow(10000., -torch.arange(width // 2, device=t.device, dtype=torch.float64) / (width // 2))
    phase = t.reshape(-1).double()[:, None] * freqs
    return torch.cat((phase.cos(), phase.sin()), -1).to(t.dtype)


def conditioner(module, timestep, context, width):
    encoded = module.time_embedder(sinusoid(timestep, width))
    encoded = encoded.reshape(*timestep.shape, -1)
    modulation = module.time_proj(module.act_fn(encoded)).unflatten(-1, (6, -1))
    return encoded, modulation, module.text_embedder(context)


def frequencies(length, width, device):
    phase = torch.arange(length, device=device, dtype=torch.float64)[:, None] * (
        10000. ** (-torch.arange(0, width, 2, device=device, dtype=torch.float64) / width))
    return torch.polar(torch.ones_like(phase), phase)


def video_frequencies(grid, width, device):
    f, h, w = grid
    hdim = wdim = 2 * (width // 6)
    tdim = width - hdim - wdim
    tf = frequencies(f, tdim, device)[:, None, None].expand(f, h, w, -1)
    hf = frequencies(h, hdim, device)[None, :, None].expand(f, h, w, -1)
    wf = frequencies(w, wdim, device)[None, None, :].expand(f, h, w, -1)
    return torch.cat((tf, hf, wf), -1).reshape(f * h * w, -1)


def rotary(x, freqs, heads):
    b, s, _ = x.shape
    z = torch.view_as_complex(x.double().reshape(b, s, heads, -1, 2))
    return torch.view_as_real(z * freqs[None, :, None]).flatten(-2).reshape(b, s, -1).to(x.dtype)


def attention(q, k, v, heads, mask=None):
    b, s, dim = q.shape
    split = lambda x: x.reshape(b, -1, heads, dim // heads).transpose(1, 2)
    out = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask, dropout_p=0.)
    return out.transpose(1, 2).reshape(b, s, dim)


def visibility(actions, video, prefix, device):
    # Current-frame tokens are shared; future video can attend to actions.
    # Actions cannot attend to future video. Token order: [video, action].
    mask = torch.zeros(video + actions, video + actions, device=device, dtype=torch.bool)
    mask[:video, :video] = True
    mask[video:, video:] = True
    mask[:prefix, prefix:video] = False
    mask[video:, :prefix] = True
    mask[prefix:video, video:] = True
    return mask[None, None]


def pre(expert, x, modulation, freqs):
    params = expert.scale_shift_table.to(modulation.dtype) + modulation
    axis = 2 if params.ndim == 4 else 1
    parts = params.chunk(6, dim=axis)
    if axis == 2:
        parts = tuple(v.squeeze(2) for v in parts)
    shift, scale, gate, fshift, fscale, fgate = parts
    h = expert.norm1(x) * (1 + scale) + shift
    a = expert.attn1
    q = rotary(a.norm_q(a.to_q(h)), freqs, a.heads)
    k = rotary(a.norm_k(a.to_k(h)), freqs, a.heads)
    return q, k, a.to_v(h), (gate, fshift, fscale, fgate)


def post(expert, x, mixed, context, context_mask, parts):
    gate, shift, scale, fgate = parts
    x = x + gate * expert.attn1.to_out[0](mixed)
    h = expert.norm2(x)
    a = expert.attn2
    # Keep context K/V attached to the training graph.
    q, k, v = a.norm_q(a.to_q(h)), a.norm_k(a.to_k(context)), a.to_v(context)
    x = x + a.to_out[0](attention(q, k, v, a.heads, context_mask[:, None, None]))
    return x + fgate * expert.ffn(expert.norm3(x) * (1 + scale) + shift)


def block_forward(block, action, video, acontext, vcontext, atime, vtime, afreq, vfreq, mask, cmask):
    qa, ka, va, pa = pre(block.action_expert, action, atime, afreq)
    qv, kv, vv, pv = pre(block.visual_expert, video, vtime, vfreq)
    mixed = attention(torch.cat((qv, qa), 1), torch.cat((kv, ka), 1),
                      torch.cat((vv, va), 1), block.action_expert.attn1.heads, mask)
    n = video.shape[1]
    return (post(block.action_expert, action, mixed[:, n:], acontext, cmask, pa),
            post(block.visual_expert, video, mixed[:, :n], vcontext, cmask, pv))


def forward_mot(model, ref_latents, noisy_latents, encoder_hidden_states=None,
                state=None, action=None, return_dict=False,
                visual_timestep=None, action_timestep=None, context_mask=None):
    if visual_timestep is None or action_timestep is None or state is None or action is None:
        raise ValueError("Both modality timesteps and state/action are required")
    if state.ndim != 3 or state.shape[1] != 1:
        raise ValueError("State must be [B,1,D]")
    if ref_latents.shape[2] != 1:
        raise ValueError("Expected one clean current-frame latent")
    context = encoder_hidden_states
    if context_mask is None:
        context_mask = context.abs().sum(-1).ne(0)
    if context_mask.shape != context.shape[:2] or context_mask.dtype != torch.bool:
        raise ValueError("context_mask must be boolean [B,text_tokens]")
    context = torch.cat((context, model.state_encoder(state)), 1)
    cmask = torch.cat((context_mask, torch.ones(state.shape[:2], device=state.device, dtype=torch.bool)), 1)
    video = torch.cat((ref_latents, noisy_latents), 2)
    pt, ph, pw = model.config.patch_size
    if any(n % p for n, p in zip(video.shape[-3:], (pt, ph, pw))) or pt != 1:
        raise ValueError("Video dimensions must be divisible by TI2V patch size")
    grid = (video.shape[2], video.shape[3] // ph, video.shape[4] // pw)
    prefix = grid[1] * grid[2]
    vx = model.patch_embedding(video).flatten(2).transpose(1, 2)
    ax = model.action_encoder(action)
    vt = visual_timestep.to(video.dtype).reshape(-1, 1).expand(-1, vx.shape[1]).clone()
    vt[:, :prefix] = 0
    at = action_timestep.to(action.dtype).reshape(-1)
    vembed, vmod, vc = conditioner(model.condition_embedder, vt, context, model.config.freq_dim)
    _, amod, ac = conditioner(model.action_condition_embedder, at, context, model.config.freq_dim)
    head_dim = model.config.attention_head_dim
    afreq = frequencies(ax.shape[1], head_dim, ax.device)
    vfreq = video_frequencies(grid, head_dim, vx.device)
    mask = visibility(ax.shape[1], vx.shape[1], prefix, vx.device)
    for block in model.blocks:
        args = (ax, vx, ac, vc, amod, vmod, afreq, vfreq, mask, cmask)
        if model.training and model.gradient_checkpointing:
            ax, vx = checkpoint(block_forward, block, *args, use_reentrant=False)
        else:
            ax, vx = block_forward(block, *args)
    shift, scale = (model.scale_shift_table.to(vembed.dtype)[None] + vembed[:, :, None]).chunk(2, 2)
    vox = model.proj_out(model.norm_out(vx) * (1 + scale.squeeze(2)) + shift.squeeze(2))
    b, f, h, w = video.shape[0], *grid
    vox = vox.reshape(b, f, h, w, pt, ph, pw, model.config.out_channels)
    vox = vox.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(b, model.config.out_channels, f*pt, h*ph, w*pw)
    aout = model.action_decoder(ax)
    if return_dict:
        return {"video": vox, "action": aout}
    return vox, aout
