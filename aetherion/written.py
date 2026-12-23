"""Written by aetherion.coder. Do not edit by hand."""


def double(xs):
    return [x * 2 for x in xs]


def add_one(xs):
    return [x + 1 for x in xs]


def negate(xs):
    return [-x for x in xs]


def square(xs):
    return [x * x for x in xs]


def reverse(xs):
    return xs[::-1]


def sort(xs):
    return sorted(xs)


def evens(xs):
    return [x for x in xs if x % 2 == 0]


def positives(xs):
    return [x for x in xs if x > 0]


def drop_first(xs):
    return xs[1:]


def drop_last(xs):
    return xs[:-1]


def running_sum(xs):
    return [sum(xs[:i + 1]) for i in range(len(xs))]


def unique(xs):
    return list(dict.fromkeys(xs))


def learned_1(xs):
    xs = double(xs)
    xs = add_one(xs)
    return xs


def learned_2(xs):
    xs = evens(xs)
    xs = square(xs)
    return xs


def learned_3(xs):
    xs = positives(xs)
    xs = sort(xs)
    return xs


def learned_4(xs):
    xs = sort(xs)
    xs = reverse(xs)
    return xs


def learned_5(xs):
    xs = learned_2(xs)
    xs = learned_1(xs)
    return xs


def learned_6(xs):
    xs = learned_3(xs)
    xs = running_sum(xs)
    return xs


def learned_7(xs):
    xs = learned_4(xs)
    xs = drop_last(xs)
    xs = unique(xs)
    return xs


def learned_8(xs):
    xs = learned_1(xs)
    xs = learned_3(xs)
    return xs


def learned_9(xs):
    xs = learned_2(xs)
    xs = learned_4(xs)
    return xs


def learned_10(xs):
    xs = learned_6(xs)
    xs = learned_8(xs)
    return xs


def learned_11(xs):
    xs = learned_9(xs)
    xs = learned_1(xs)
    return xs
