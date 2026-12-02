"""Finite epochs with exact rank-batch resume positioning."""
def epoch_batches(loader, completed_updates, *, on_epoch=None):
    from accelerate import skip_first_batches
    per_epoch=len(loader)
    if per_epoch<=0 or completed_updates<0:raise ValueError('Invalid epoch position')
    epoch,skip=divmod(completed_updates,per_epoch)
    while True:
        loader.set_epoch(epoch)
        if on_epoch is not None:on_epoch(epoch)
        current=skip_first_batches(loader,skip) if skip else loader
        # skip_first_batches creates a new DataLoaderShard; preserve its epoch.
        if hasattr(current,'set_epoch'):current.set_epoch(epoch)
        yield from current
        epoch+=1;skip=0
