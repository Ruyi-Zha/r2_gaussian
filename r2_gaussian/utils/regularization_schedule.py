"""Scalar schedules, independent of tensors and evaluation ground truth."""


def continuous_tv_weight(iteration, base, start, decay_start=0, decay_end=0):
    if iteration < start:
        return 0.0
    ramp = min(1.0, (iteration-start+1)/1000.0)
    if decay_end > 0:
        decay = max(0.0, min(1.0, (decay_end-iteration)/(decay_end-decay_start)))
    else:
        decay = 1.0
    return base*ramp*decay
