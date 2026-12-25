"""Воздух поднимается через две смещённые щели и опускается к противоположному окну."""

from datum.build import P, part
from datum.geom import box, diff, union


@part("корпус", color="#7395aa", print_up="+Z")
def body():
    return diff(box(0, P.L, 0, P.W, 0, P.H-P.T), [
        box(P.T, P.L-P.T, P.T, P.W-P.T, P.T, P.H),
        box(-P.T, 2*P.T, P.Y0, P.Y1, P.T, P.LOW),
        box(P.L-2*P.T, P.L+P.T, P.Y2, P.Y3, P.T, P.LOW),
    ])


@part("крышка", color="#a6b0bd", print_up="+Z")
def lid():
    return box(0, P.L, 0, P.W, P.H-P.T, P.H)


@part("каналы", color="#df9452", print_up="-Y")
def channels():
    walls = [box(P.L/2-P.T, P.L/2+P.T, P.T, P.W-P.T, P.T, P.HIGH+P.T)]
    # Задняя стенка вставки держит все шесть полок.
    walls.append(box(P.T, P.L-P.T, P.W-2*P.T, P.W-P.T, P.T, P.HIGH+P.T))
    for z, start, end in [(P.LOW, P.A, P.B), (P.HIGH, P.B, P.C)]:
        for x0, x1 in [(P.T, start), (end, P.L-end), (P.L-start, P.L-P.T)]:
            walls.append(box(x0, x1, P.T, P.W-P.T, z, z+P.T))
    return union(walls)
