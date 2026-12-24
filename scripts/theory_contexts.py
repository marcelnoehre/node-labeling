'''
Named versions of the theory contexts (`data/test/contexts/theory/*.cxt`, objects g1, g2, ..., attributes m1, ...).

Every finite lattice L is the concept lattice of its standard context (J(L), M(L), <=), so the objects are its
join-irreducible and the attributes its meet-irreducible elements. This script builds these contexts from the
definition of each lattice and names both by the lattice elements themselves, in the usual notation:

    boolean_Bn        subsets of {1, ..., n}: singletons / complements of singletons
    divisor_Dn        divisors of n: prime powers / divisors that lack a power of one prime only
    partition_Pin     partitions of {1, ..., n} by refinement: one block of two / two blocks (12|3|4, 123|4)
    subspace_L3_Fq    subspaces of F_q^3: points <v> / planes, written as equations (x + y = 0)
    distributive_FDn  free bounded distributive lattice: meets / joins of generators (1 = empty meet, 0 = empty join)
    modular_FM3       free modular lattice on a, b, c: terms

Each named context is checked to equal the original one up to the order of its rows and columns, then written in
Burmeister format under the same file name; `cxt_labels_to_graphml.py` puts the names onto the drawings:

    uv run python scripts/theory_contexts.py data/test/contexts/theory data/test/contexts/theory-named
    uv run python scripts/cxt_labels_to_graphml.py data/test/contexts/theory-named data/test/dimflux/theory data/test/labeled/theory
'''
import argparse
import itertools
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher, categorical_node_match

from cxt_labels_to_graphml import read_cxt

Named = Tuple[List[str], List[str], List[List[bool]]]


def _context(objects: List, attributes: List, leq: Callable, g_name: Callable, m_name: Callable) -> Named:
    '''
    Returns
    -------
    objects, attributes, crosses : Named
        names and incidence of the context (objects, attributes, leq)
    '''
    return [g_name(g) for g in objects], [m_name(m) for m in attributes], \
        [[bool(leq(g, m)) for m in attributes] for g in objects]


def boolean(n: int) -> Named:
    '''
    Returns
    -------
    context : Named
        power set of {1, ..., n}
    '''
    S = frozenset(range(1, n + 1))
    name = lambda X: rf'$\{{{",".join(map(str, sorted(X)))}\}}$'
    return _context([frozenset({i}) for i in sorted(S)], [S - {i} for i in sorted(S)], frozenset.issubset, name, name)


def divisor(n: int) -> Named:
    '''
    Returns
    -------
    context : Named
        divisors of n, ordered by divisibility
    '''
    primes: Dict[int, int] = {}
    rest, p = n, 2
    while rest > 1:
        while rest % p == 0:
            primes[p] = primes.get(p, 0) + 1
            rest //= p
        p += 1
    powers = [p ** k for p, e in primes.items() for k in range(1, e + 1)]
    # meet-irreducible: all primes at full exponent except one
    lacking = [n // q for q in powers]
    return _context(sorted(powers), sorted(lacking), lambda g, m: m % g == 0, str, str)


def partition(n: int) -> Named:
    '''
    Returns
    -------
    context : Named
        partitions of {1, ..., n}, ordered by refinement
    '''
    def blocks(P):
        return tuple(sorted(tuple(sorted(B)) for B in P))
    S = range(1, n + 1)
    atoms = [blocks([pair] + [(i,) for i in S if i not in pair]) for pair in itertools.combinations(S, 2)]
    coatoms = [blocks([(1, *rest), [i for i in S if i != 1 and i not in rest]])
               for k in range(n - 2, -1, -1) for rest in itertools.combinations(range(2, n + 1), k)]
    refines = lambda P, Q: all(any(set(B) <= set(C) for C in Q) for B in P)
    name = lambda P: f'${"|".join("".join(map(str, B)) for B in P)}$'
    return _context(atoms, coatoms, refines, name, name)


def subspace(q: int) -> Named:
    '''
    Returns
    -------
    context : Named
        subspaces of F_q^3 (q prime), ordered by inclusion
    '''
    # one normal vector per point / plane: first nonzero entry 1
    normal = [v for v in itertools.product(range(q), repeat=3) if any(v) and next(c for c in v if c) == 1]
    normal.sort(key=lambda v: (sum(c > 0 for c in v), [-c for c in v]))

    def plane(v):
        return f'${"+".join(("" if c == 1 else str(c)) + x for c, x in zip(v, "xyz") if c)}=0$'
    return _context(normal, normal, lambda g, m: sum(a * b for a, b in zip(g, m)) % q == 0,
                    lambda v: rf'$\langle {"".join(map(str, v))}\rangle$', plane)


def distributive(n: int) -> Named:
    '''
    Returns
    -------
    context : Named
        free bounded distributive lattice on n generators; the meet of X lies below the join of Y iff X and Y meet
    '''
    gens = 'abcd'[:n]
    sets = [X for k in range(n + 1) for X in itertools.combinations(gens, k)]
    term = lambda X, op, empty: f'${op.join(X) if X else empty}$'
    return _context(sets, sets, lambda X, Y: bool(set(X) & set(Y)),
                    lambda X: term(X, r'\wedge ', '1'), lambda Y: term(Y, r'\vee ', '0'))


def modular() -> Named:
    '''
    Returns
    -------
    context : Named
        free modular lattice on a, b, c, as the sublattice of (free distributive lattice) x M3 generated by the three
        pairs of generators
    '''
    # distributive part: monotone Boolean functions as bit masks over the 8 assignments; M3 = {0, a, b, c, 1}
    def meet3(x, y):
        return x if x == y or y == '1' else y if x == '1' else '0'

    def join3(x, y):
        return x if x == y or y == '0' else y if x == '0' else '1'
    meet = lambda p, r: (p[0] & r[0], meet3(p[1], r[1]))
    join = lambda p, r: (p[0] | r[0], join3(p[1], r[1]))
    a, b, c = ((sum(1 << s for s in range(8) if s >> i & 1), g) for i, g in enumerate('abc'))
    elements = {a, b, c}
    while True:
        more = {op(p, r) for p in elements for r in elements for op in (meet, join)} - elements
        if not more:
            break
        elements |= more
    assert len(elements) == 28
    leq = lambda p, r: meet(p, r) == p

    def irreducible(p, below):
        others = [r for r in elements if r != p and below(r, p)]
        return any(all(below(s, r) for s in others) for r in others)
    J = {p for p in elements if irreducible(p, leq)}
    M = {p for p in elements if irreducible(p, lambda r, s: leq(s, r))}
    W, V = r'\wedge ', r'\vee '
    j_names = {a: 'a', b: 'b', c: 'c', meet(a, b): f'a{W}b', meet(a, c): f'a{W}c', meet(b, c): f'b{W}c',
               meet(a, join(b, c)): f'a{W}(b{V}c)', meet(b, join(a, c)): f'b{W}(a{V}c)', meet(c, join(a, b)): f'c{W}(a{V}b)'}
    m_names = {a: 'a', b: 'b', c: 'c', join(a, b): f'a{V}b', join(a, c): f'a{V}c', join(b, c): f'b{V}c',
               join(a, meet(b, c)): f'a{V}(b{W}c)', join(b, meet(a, c)): f'b{V}(a{W}c)', join(c, meet(a, b)): f'c{V}(a{W}b)'}
    assert set(j_names) == J and set(m_names) == M
    return _context(list(j_names), list(m_names), leq, lambda p: f'${j_names[p]}$', lambda p: f'${m_names[p]}$')


FAMILIES = [
    (r'boolean_B(\d+)', boolean), (r'divisor_D(\d+)', divisor), (r'partition_Pi(\d+)', partition),
    (r'subspace_L3_F(\d+)', subspace), (r'distributive_FD(\d+)', distributive), (r'modular_FM3', modular),
]


def same_context(crosses: List[List[bool]], path: Path) -> bool:
    '''
    Returns
    -------
    same : bool
        whether the incidence equals that of the context file up to the order of rows and columns
    '''
    objects, attributes, rows = read_cxt(path)

    def graph(g, m, pairs):
        B = nx.Graph()
        B.add_nodes_from((('g', i) for i in range(g)), side='g')
        B.add_nodes_from((('m', j) for j in range(m)), side='m')
        B.add_edges_from((('g', i), ('m', j)) for i, j in pairs)
        return B
    A = graph(len(crosses), len(crosses[0]), [(i, j) for i, row in enumerate(crosses) for j, x in enumerate(row) if x])
    B = graph(len(objects), len(attributes), [(i, j) for i, row in enumerate(rows) for j in row])
    return GraphMatcher(A, B, node_match=categorical_node_match('side', None)).is_isomorphic()


def main():
    parser = argparse.ArgumentParser(description='Write the theory contexts with the names of the lattice elements')
    parser.add_argument('contexts', type=Path, help='directory with the original contexts')
    parser.add_argument('out', type=Path, help='output directory')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for path in sorted(args.contexts.glob('*.cxt')):
        build, match = next(((f, m) for pattern, f in FAMILIES if (m := re.fullmatch(pattern, path.stem))), (None, None))
        if build is None:
            print(f'{path.name}: unknown lattice, skipped')
            failed = True
            continue
        objects, attributes, crosses = build(*map(int, match.groups()))
        if not same_context(crosses, path):
            print(f'{path.name}: the named context differs from the original one')
            failed = True
            continue
        rows = [''.join('x' if x else '.' for x in row) for row in crosses]
        (args.out / path.name).write_text(
            '\n'.join(['B', '', str(len(objects)), str(len(attributes)), '', *objects, *attributes, *rows]) + '\n',
            encoding='utf-8'
        )
        print(f'{path.name}: objects {", ".join(objects)}; attributes {", ".join(attributes)}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
