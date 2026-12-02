"""Tensor contracts shared by training readers and policy callers."""
import torch


def validate_mask(mask, batch_size, name="action_dim_mask"):
    if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
            or mask.shape != (batch_size, 94) or not mask.any(-1).all()):
        raise ValueError(f"{name} must be nonempty boolean [batch,94]")


def validate_state_action(state, action_mask, action=None, *, state_mask=None,
                          normalized_state=False):
    if (not isinstance(state, torch.Tensor) or state.ndim != 3
            or state.shape[1:] != (1, 94) or state.shape[0] < 1):
        raise ValueError("state must be [batch,1,94]")
    size = state.shape[0]
    validate_mask(action_mask, size)
    if state_mask is None:
        state_mask = action_mask
    else:
        validate_mask(state_mask, size, "state_dim_mask")
    values = [("state", state, state_mask)]
    if action is not None:
        if not isinstance(action, torch.Tensor) or action.shape != (size, 32, 94):
            raise ValueError("action must be [batch,32,94]")
        values.append(("action", action, action_mask))
    for name, value, mask in values:
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"{name} must be finite floating point")
        if value.masked_select(~mask.to(value.device)[:, None]).count_nonzero():
            raise ValueError(f"Inactive {name} slots must be zero")
    if normalized_state and (state.abs() > 1.00001).any():
        raise ValueError("state must be normalized to [-1,1]")


def validate_images(images, batch_size, *, training=False, name="images"):
    if (not isinstance(images, torch.Tensor) or images.ndim != 5
            or images.shape[0] != batch_size or images.shape[1] < 1
            or images.shape[2] != 3
            or any(size < 32 or size % 32 for size in images.shape[-2:])):
        raise ValueError(f"{name} must be [batch,frames,3,H,W], H/W positive multiples of 32")
    if training and (images.shape[1] < 5 or (images.shape[1] - 1) % 4):
        raise ValueError("Training images must contain 4k+1 frames, k>=1")
    if (not images.is_floating_point() or not torch.isfinite(images).all()
            or (images.abs() > 1.00001).any()):
        raise ValueError(f"{name} must be finite floating point normalized to [-1,1]")


def validate_prompts(prompts, batch_size):
    if isinstance(prompts, str):
        prompts = [prompts]
    if (not isinstance(prompts, (list, tuple)) or len(prompts) != batch_size
            or any(not isinstance(value, str) or not value.strip() for value in prompts)):
        raise ValueError("Expected one nonempty prompt per sample")


def validate_batch(batch, *, precomputed_video=False, precomputed_text=False):
    validate_state_action(batch["state"], batch["action_dim_mask"], batch["action"],
                          state_mask=batch.get("state_dim_mask"))
    size = batch["state"].shape[0]
    if not precomputed_video:
        validate_images(batch["images"], size, training=True)
        validate_images(batch["ref_images"], size, name="ref_images")
        if batch["ref_images"].shape[-2:] != batch["images"].shape[-2:]:
            raise ValueError("Reference and training images must have the same spatial shape")
    if not precomputed_text:
        validate_prompts(batch["prompt"], size)
