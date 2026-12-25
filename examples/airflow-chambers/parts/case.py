"""Два уровня сообщаются перед полкой. Вентиляторы слева, выпуски сбоку и сверху."""

from datum.build import P, part
from datum.geom import box, diff


@part("корпус", color="#7496ab", print_up="+Z")
def body():
    return diff(box(0, 96, 0, 48, 0, 44), [
        box(4, 92, 4, 44, 4, 46),
        box(-1, 5, 16, 32, 8, 20),
        box(-1, 5, 16, 32, 28, 40),
        box(68, 84, 43, 49, 8, 20),
    ])


@part("крышка", color="#a6b0bd", print_up="+Z")
def lid():
    return diff(box(0, 96, 0, 48, 44, 48), [box(68, 84, 16, 32, 43, 49)])


@part("полка", color="#e99844", print_up="+Z")
def shelf():
    return box(P.START, 92, 4, 44, 22, 26)
