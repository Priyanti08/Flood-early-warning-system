"""Short bench trends. Time in seconds, stages in cm. No river datum."""
from math import isfinite
from statistics import median


def slope(samples):
    """Least squares, cm/h. Require six points and 4 s in the last 30 s."""
    if not samples:
        return None
    if not all(isfinite(t) and isfinite(h) for t, h in samples):
        raise ValueError("Non-finite sample")
    if any(a[0] >= b[0] for a, b in zip(samples, samples[1:])):
        raise ValueError("Expected increasing timestamps")
    latest = samples[-1][0]
    pairs = [(t-latest, h) for t, h in samples if t >= latest-30]
    m = median(h for _, h in pairs)
    kept = [(t,h) for t,h in pairs if abs(h-m) <= 20]
    if len(kept) < 6 or kept[-1][0]-kept[0][0] < 4 or kept[-1][0] != 0:
        return None
    tx = sum(t for t,_ in kept)/len(kept)
    hy = sum(h for _,h in kept)/len(kept)
    return 3600*sum((t-tx)*(h-hy) for t,h in kept)/sum((t-tx)**2 for t,_ in kept)


def projections(height, rate):
    if rate is None or not all(map(isfinite, (height,rate))):
        return {}
    return {str(h): round(height + h*rate, 2) for h in (1,3,6)}


def eta_hours(height, rate, target):
    if rate is None or not all(map(isfinite, (height,rate,target))):
        return None
    if height >= target:
        return 0.
    return (target-height)/rate if rate > 0 else None
