"""Paper §6.5. Assumed inflow, not a calibrated reach or release schedule."""
import csv
import math
import sys


def route(step, k=3.5, x=0.2):
    if not (step > 0 and k > 0 and 0 <= x <= .5):
        raise ValueError("Require positive time step and K, 0 <= X <= 0.5")
    den = 2*k*(1-x)+step
    a, b, c = (step-2*k*x)/den, (step+2*k*x)/den, (2*k*(1-x)-step)/den
    # Keep the negative-coefficient example to show undershoot.
    previous = out = 100.
    for i in range(math.ceil(120/step)+1):
        t = step*i
        inflow = 100 + 400 * max(0., 1-abs(t-6)/6)
        if i:
            out = a*inflow+b*previous+c*out
        yield step, t, inflow, out, a, b, c
        previous = inflow


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["step_h","hour","in_m3_s","out_m3_s","C0","C1","C2"])
    for dt in (2, .5):
        w.writerows(route(dt))
