"""Упрощённая рамка без ступицы и лопаток. За ней канал с двумя свободными окнами."""
from datum.build import P, part
from datum.geom import box, cyl_x, diff


@part("вентилятор", color="#458e9d", print_up="+X")
def fan():
    w, t = P.WIDTH, P.DEPTH
    return diff(box(0, t, 0, w, 0, w), [cyl_x(P.OPENING, -1, t + 1, y=w/2, z=w/2, n=96)])


@part("канал", color="#708699", print_up="+X")
def duct():
    w, t = P.WIDTH, P.DEPTH
    end = t + 2*w
    return diff(box(t, end, 0, w, 0, w), [
        box(t-1, end-.1*w, .05*w, .95*w, .05*w, .95*w),
        box(end-.15*w, end+1, .10*w, .45*w, .20*w, .80*w),
        box(end-.15*w, end+1, .55*w, .90*w, .20*w, .80*w),
    ])
