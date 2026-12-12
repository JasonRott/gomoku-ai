"""D4 source-index to destination-index maps."""
from functools import cache


@cache
def mappings(size):
    maps = []
    for reflect in (False,True):
        for turns in range(4):
            indices = []
            for a in range(size*size):
                r,c = divmod(a,size)
                if reflect:
                    c = size-1-c
                for _ in range(turns):
                    r,c = c,size-1-r
                indices.append(r*size+c)
            maps.append(tuple(indices))
    return tuple(maps)


def inverse(mapping):
    result = [0]*len(mapping)
    for src,dest in enumerate(mapping):
        result[dest] = src
    return tuple(result)


def transform(values,mapping):
    return tuple(values[i] for i in inverse(mapping))
