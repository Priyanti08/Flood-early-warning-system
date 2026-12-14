"""Illustrative synthetic stage curves; no observed flood data or hardware input."""
def crossing(k, target=89.0):
    # L(h) = 30 + 5h + k*h**3, with h in hours and L in cm.
    if k < 0 or target < 30:
        raise ValueError("Requires nonnegative acceleration and target at or above 30 cm")
    lo, hi = 0.0, (target - 30.0) / 5.0
    for _ in range(64):
        mid = (lo + hi) / 2
        if 30 + 5*mid + k*mid**3 < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

if __name__ == "__main__":
    print("k_cm_per_h3,cubic_crossing_h,linear_crossing_h,overestimate_h")
    for k in (0, .05, .1, .2, .4, .8, 1.5):
        h = crossing(k)
        assert abs(30 + 5*h + k*h**3 - 89) < 1e-9
        print(f"{k:g},{h:.4f},11.8000,{11.8-h:.4f}")
