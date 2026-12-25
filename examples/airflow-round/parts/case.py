"""Два выхода из цилиндрического корпуса с горизонтальной перегородкой."""

from datum.build import P, part
from datum.geom import box, cyl_x, diff, intersect


@part("корпус", color="#7496ab", print_up="+X")
def body():
    return diff(cyl_x(40, 0, 72, n=96), [
        cyl_x(36, 12, 60, n=96),
        cyl_x(16, -1, 13, n=64),
        cyl_x(P.UPPER, 59, 73, z=9, n=64),
        cyl_x(12, 59, 73, z=-9, n=64),
    ])


@part("полка", color="#e99844", print_up="+Z")
def shelf():
    return intersect([cyl_x(36, 30, 60, n=96), box(30, 60, -20, 20, -2, 2)])
