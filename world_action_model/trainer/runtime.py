"""GWP06 canonical94 flow-matching training runtime."""
import torch
from world_action_model.inputs import validate_batch, validate_mask

@torch.no_grad()
def encode_video(trainer, images):
    images = images.to(trainer.dtype)
    return torch.cat([trainer.vae.encode(sample[None].permute(0,2,1,3,4),
                       [trainer.latents_mean, trainer.latents_std]) for sample in images], 0)


@torch.no_grad()
def encode_text(trainer, prompts):
    prompts = [prompts] if isinstance(prompts, str) else list(prompts)
    cache, current, missing = trainer._prompt_embedding_cache, {}, []
    for prompt in dict.fromkeys(prompts):
        if prompt in cache:
            current[prompt] = cache[prompt]
            cache.move_to_end(prompt)
        else:
            missing.append(prompt)
    for start in range(0, len(missing), trainer._text_micro_batch_size):
        group = missing[start:start+trainer._text_micro_batch_size]
        ids, mask = trainer.tokenizer(group, return_mask=True, add_special_tokens=True,
            max_length=512, padding='max_length', truncation=True)
        ids, mask = ids.to(trainer.device), mask.to(trainer.device)
        context = trainer.text_encoder(ids, mask)
        mask = mask.bool()
        context = context.masked_fill(~mask[:, :, None], 0)
        if not torch.isfinite(context).all():
            raise FloatingPointError('Non-finite frozen T5 context')
        for position, prompt in enumerate(group):
            current[prompt] = (context[position].detach().clone(), mask[position].detach().clone())
            cache[prompt] = current[prompt]
            cache.move_to_end(prompt)
            while len(cache) > trainer._text_cache_size:
                cache.popitem(last=False)
    context = torch.stack([current[prompt][0] for prompt in prompts])
    mask = torch.stack([current[prompt][1] for prompt in prompts])
    return context, mask


@torch.no_grad()
def precomputed_text(trainer, batch):
    if 'prompt_embeds' not in batch or 'prompt_mask' not in batch:
        raise KeyError('precomputed text mode requires prompt_embeds and prompt_mask')
    context = batch['prompt_embeds'].to(device=trainer.device, dtype=trainer.dtype)
    mask = batch['prompt_mask'].to(device=trainer.device, dtype=torch.bool)
    if (context.ndim != 3 or context.shape[0] != mask.shape[0]
            or context.shape[1] != mask.shape[1] or context.shape[2] != 4096
            or not mask.any(-1).all() or not torch.isfinite(context).all()):
        raise ValueError(f'invalid precomputed text batch: {tuple(context.shape)} / {tuple(mask.shape)}')
    # Trim only trailing padding; valid tokens may follow gaps or left padding.
    length = int(mask.nonzero(as_tuple=False)[:, 1].max().item()) + 1
    context, mask = context[:, :length], mask[:, :length]
    context = context.masked_fill(~mask[:, :, None], 0)
    return context, mask


def window_weights(batch, size, horizon, device):
    """Validate optional temporal masks and distributed padding weights."""
    steps = torch.as_tensor(batch.get('valid_steps', [horizon] * size), device=device)
    if (steps.shape != (size,) or steps.dtype == torch.bool or steps.is_floating_point()
            or steps.is_complex() or (steps < 1).any() or (steps > horizon).any()):
        raise ValueError('valid_steps must contain one integer in [1, action_horizon] per sample')
    full_video = torch.as_tensor(batch.get('full_video', [True] * size), device=device)
    if full_video.shape != (size,) or full_video.dtype != torch.bool:
        raise ValueError('full_video must be boolean [batch]')
    weights = torch.as_tensor(batch.get('sample_weight', [1.] * size), device=device)
    if (weights.shape != (size,) or weights.is_complex() or
            not torch.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError('sample_weight must be finite nonnegative [batch]')
    valid = torch.arange(horizon, device=device)[None] < steps[:, None]
    return steps, valid, full_video, weights


def compute_losses(trainer, predicted, target, visual, visual_target, batch):
    if predicted.shape != target.shape or predicted.shape[-1] != 94:
        raise ValueError('GWP06 prediction/target shape mismatch')
    validate_mask(batch['action_dim_mask'], predicted.shape[0])
    mask = batch['action_dim_mask'].to(device=predicted.device)
    squared = (predicted.float()-target.float()).square()
    if any(key in batch for key in ('valid_steps', 'full_video', 'sample_weight')):
        if visual.ndim != 5 or visual.shape != visual_target.shape or visual.shape[0] != predicted.shape[0]:
            raise ValueError('Invalid video prediction/target shape')
        steps, valid, full_video, weights = window_weights(
            batch, predicted.shape[0], predicted.shape[1], predicted.device)
        error_per_frame = (squared * mask[:, None]).sum(-1) / mask.sum(-1)[:, None]
        per_action = (error_per_frame * valid).sum(-1) / steps
        action_loss = (weights * per_action).mean()
        future_error = visual[:, :, 1:].float() - visual_target[:, :, 1:].float()
        per_video = future_error.square().flatten(1).sum(1) / visual[0].numel()
        visual_loss = (weights * full_video * per_video).mean()
    else:
        action_loss = ((squared*mask[:,None]).sum(-1)/mask.sum(-1)[:,None]).mean()
        video_mask = torch.ones_like(visual[:, :1])
        video_mask[:, :, :1] = 0
        visual_loss = ((visual.float()-visual_target.float())*video_mask).square().mean()
    if not torch.isfinite(action_loss) or not torch.isfinite(visual_loss):
        raise FloatingPointError('Non-finite GWP06 objective')
    return dict(visual_loss=visual_loss, action_loss=action_loss)


def forward_batch(trainer, batch):
    cached_video = getattr(trainer, '_precomputed_video_latents', False)
    validate_batch(batch, precomputed_video=cached_video,
                   precomputed_text=getattr(trainer, '_precomputed_text_embeddings', False))
    action, state = batch['action'], batch['state']
    size = action.shape[0]
    if cached_video:
        if 'video_latents' not in batch:
            raise KeyError('precomputed video mode requires video_latents')
        latents = batch['video_latents'].to(device=trainer.device).float()
        if latents.ndim != 5 or latents.shape[0] != size or latents.shape[2] < 2 or not torch.isfinite(latents).all():
            raise ValueError('Expected finite cached video latents [batch, channels, frames, height, width]')
    elif 'video_latents' in batch:
        raise ValueError('Enable precomputed_video_latents to train with cached features')
    window = (window_weights(batch, size, action.shape[1], action.device)
              if any(key in batch for key in ('valid_steps', 'full_video', 'sample_weight')) else None)
    visual_timestep, visual_sigma = trainer.get_timestep_and_sigma(size, 5, trainer.visual_flow_shift)
    action_timestep, action_sigma = trainer.get_timestep_and_sigma(size, 3, trainer.action_flow_shift)
    if cached_video:
        action = action.float()
    else:
        latents = trainer.forward_vae(batch['images']).float()
    video_noise, action_noise = torch.randn_like(latents), torch.randn_like(action)
    noisy_video = latents*(1-visual_sigma)+video_noise*visual_sigma
    noisy_action = action*(1-action_sigma)+action_noise*action_sigma
    reference = latents[:, :, :1].to(trainer.dtype) if cached_video else trainer.forward_vae(batch['ref_images'][:, :1])
    future = noisy_video[:, :, 1:]
    if window is not None:
        _, valid, full_video, _ = window
        noisy_action = noisy_action * valid[:, :, None]
        future = future * full_video[:, None, None, None, None]
    if getattr(trainer, '_precomputed_text_embeddings', False):
        context, context_mask = precomputed_text(trainer, batch)
    else:
        context, context_mask = encode_text(trainer, batch['prompt'])
    visual, predicted = trainer.model('transformer', ref_latents=reference,
        noisy_latents=future.to(trainer.dtype),
        visual_timestep=visual_timestep, action_timestep=action_timestep,
        encoder_hidden_states=context, context_mask=context_mask,
        state=state.to(trainer.dtype), action=noisy_action.to(trainer.dtype), return_dict=False)
    return compute_losses(trainer, predicted, action_noise-action, visual, video_noise-latents, batch)
