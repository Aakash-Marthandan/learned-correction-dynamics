def step(self, state:Dict[str, torch.Tensor], y:torch.Tensor):
    state_dtype = state["y"].dtype
    if y.dtype != state_dtype:
        y = y.to(state_dtype)

    with torch.no_grad():
        residues = (state['y'].detach() - y.detach()).norm(p=torch.inf, dim=-1) / (y.detach().norm(p=torch.inf, dim=-1) + self.eps)
        residues = residues.max(dim=1)[0]

    stepsize = state['stepsize']
    if stepsize.dtype != state_dtype:
        stepsize = stepsize.to(state_dtype)
    state['y'] = y * stepsize + state['y'] * (1 - stepsize) + self.additive_noise_std * torch.randn_like(state['y'])

    # Track per-sample best iterate; require improvement of at least 0.01
    # so slow monotonic drift doesn't keep resetting patience.
    improved = residues < state['best_residues']

    # update patience and lowest residue
    state['residues'] = residues
    state['best_residues'] = torch.where(improved, residues, state['best_residues'])
    state['patience'] = torch.where(improved, self.decay_patience, state['patience']-1)

    # update damping factor, reset patience
    adapt = (state['patience'] <= 0) & (state['residues'] >= self.fp_thresh)
    state['patience'] = torch.where(adapt, self.decay_patience, state['patience'])
    stepsize_dtype = state['stepsize'].dtype
    # if not self.training:
    state['stepsize'] = state['stepsize'] * torch.where(adapt, self.stepsize_decay, 1).to(stepsize_dtype).reshape(-1, 1, 1)

    state['iter_idx'] = state['iter_idx'] + 1
    return state
