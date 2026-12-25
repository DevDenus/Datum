"""Два соосных окна, поток вынужден обойти перегородку со стороны +Y."""

from datum.build import P, part
from datum.geom import box, diff


@part("корпус", color="#7496ab", print_up="+Z")
def body():
    return diff(box(0, P.L, 0, P.W, 0, P.H-P.T), [
        box(P.T, P.L-P.T, P.T, P.W-P.T, P.T, P.H),
        box(-P.T, P.L+P.T, P.Y0, P.Y1, P.Z0, P.Z1),
    ])


@part("крышка", color="#a6b0bd", print_up="+Z")
def lid():
    return box(0, P.L, 0, P.W, P.H-P.T, P.H)


@part("перегородка", color="#e99844", print_up="+Z")
def baffle():
    return box(P.L/2-P.T, P.L/2+P.T, P.T, P.W-P.T-P.GAP, P.T, P.H-P.T)
