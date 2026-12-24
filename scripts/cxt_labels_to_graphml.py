'''
Put the object and attribute labels of formal contexts (.cxt) onto unlabeled drawings (.graphml) of their concept
lattices, e.g. dimdraw / dim_flux drawings that only carry node `x`/`y` and the cover relations.

For each drawing, the concept lattice of the context with the same name is computed and matched to the drawing's
graph (an isomorphism of the Hasse diagrams, edges pointing downwards). Every node then gets, as `;`-separated
strings, the objects (`extent`) and attributes (`intent`) its concept introduces, as `cxt_to_graphml.py` writes them,
so each object and attribute labels exactly one node. Names are made LaTeX-safe (`#` → `\\#`, `∈` → `$\\in$`, ...),
because node-labeling sets the labels with LaTeX; names that are LaTeX math already (`$...$`) are kept, with macros
the preamble lacks replaced (`\\mathbb` → `\\mathbf`, `\\powerset` → `\\mathcal{P}`, `\\BV` → `\\mathrm{BV}`).
Node ids, coordinates and edges stay as in the drawing.

If the lattice has automorphisms, several matchings exist; all of them give a correct diagram. The script takes the
one whose objects and attributes, read left to right in the drawing, are closest to their order in the context.

    uv run python scripts/cxt_labels_to_graphml.py data/test/contexts/real-world data/test/dimflux/real-world data/test/labeled/real-world

Drawings without a context of the same name (`-` and `_` are treated alike, case is ignored) are skipped and reported.
'''
import argparse
import itertools
import re
import sys
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple

import networkx as nx
from networkx.algorithms.isomorphism import DiGraphMatcher

MAX_MATCHINGS = 100_000

Context = Tuple[List[str], List[str], List[FrozenSet[int]]]


def read_cxt(path: Path) -> Context:
    '''
    Parameters
    ----------
    path : Path
        context in Burmeister format

    Returns
    -------
    objects, attributes, rows : Context
        object names, attribute names, and for each object the indices of its attributes
    '''
    lines = path.read_text(encoding='utf-8').splitlines()
    if not lines or lines[0].strip() != 'B':
        raise ValueError(f'{path}: not a Burmeister context')
    i = 1
    numbers = []
    while len(numbers) < 2:
        line = lines[i].strip()
        if re.fullmatch(r'\d+', line):
            numbers.append(int(line))
        elif numbers:
            raise ValueError(f'{path}: expected the number of attributes in line {i + 1}')
        i += 1
    g, m = numbers
    while not lines[i].strip():
        i += 1
    names = [line.strip() for line in lines[i:i + g + m]]
    rows = [line.strip() for line in lines[i + g + m:] if line.strip()]
    if len(rows) != g or any(len(row) != m for row in rows):
        raise ValueError(f'{path}: expected {g} rows of {m} crosses')
    incidence = [frozenset(j for j, c in enumerate(row) if c in 'Xx') for row in rows]
    return names[:g], names[g:], incidence


def concept_lattice(context: Context) -> nx.DiGraph:
    '''
    Parameters
    ----------
    context : Context
        formal context

    Returns
    -------
    lattice : nx.DiGraph
        Hasse diagram, edges from a concept to its lower covers; node = intent (frozenset of attribute indices),
        with `extent` (frozenset of object indices), `objects` / `attributes` (indices of the introduced ones)
    '''
    objects, attributes, rows = context
    every = frozenset(range(len(attributes)))
    intents = {every}
    for row in rows:
        intents |= {intent & row for intent in intents}
    extent = {B: frozenset(g for g, row in enumerate(rows) if B <= row) for B in intents}
    order = sorted(intents, key=len)
    lattice = nx.DiGraph()
    for B in order:
        lattice.add_node(B, extent=extent[B])
    for B in order:
        # upper covers of B: the maximal intents strictly inside B
        uppers = [C for C in intents if C < B]
        for C in uppers:
            if not any(C < D < B for D in uppers):
                lattice.add_edge(C, B)
    for g, row in enumerate(rows):
        lattice.nodes[row].setdefault('objects', []).append(g)
    for a in range(len(attributes)):
        concept = max((B for B in intents if a in B), key=lambda B: len(extent[B]))
        lattice.nodes[concept].setdefault('attributes', []).append(a)
    return lattice


def read_drawing(path: Path) -> nx.DiGraph:
    '''
    Parameters
    ----------
    path : Path
        drawing with node `x` / `y` (larger y = higher) and the cover relations as edges

    Returns
    -------
    drawing : nx.DiGraph
        the drawing, edges directed downwards (from the higher node to the lower one)
    '''
    G = nx.read_graphml(path, node_type=int)
    D = nx.DiGraph()
    D.add_nodes_from(G.nodes(data=True))
    for u, v in G.edges():
        upper, lower = (u, v) if G.nodes[u]['y'] >= G.nodes[v]['y'] else (v, u)
        if G.nodes[u]['y'] == G.nodes[v]['y']:
            raise ValueError(f'{path}: horizontal edge {u} - {v}')
        D.add_edge(upper, lower)
    return D


def _disorder(mapping: Dict, lattice: nx.DiGraph, drawing: nx.DiGraph) -> Tuple[int, int]:
    '''
    Number of object pairs and attribute pairs whose left-to-right order in the drawing differs from the context.
    '''
    result = []
    for key in ('objects', 'attributes'):
        xs = []
        for concept, node in mapping.items():
            for index in lattice.nodes[concept].get(key, []):
                xs.append((index, drawing.nodes[node]['x']))
        xs.sort()
        result.append(sum(1 for (_, a), (_, b) in itertools.combinations(xs, 2) if a > b + 1e-9))
    return tuple(result)


class _LatticeMatcher(DiGraphMatcher):
    '''
    Isomorphisms of two Hasse diagrams (edges downwards), found in the same order as by `DiGraphMatcher`, but with
    far fewer dead ends: an isomorphism keeps the order, the joins and the meets, so a pair of nodes is dropped as soon
    as one of these differs. Without it, the search does not end for large symmetric lattices (e.g. partitions of 5).
    '''

    def __init__(self, G1: nx.DiGraph, G2: nx.DiGraph):
        '''
        Parameters
        ----------
        G1, G2 : nx.DiGraph
            Hasse diagrams of two lattices
        '''
        super().__init__(G1, G2)
        self.bounds = [self._bounds(G) for G in (G1, G2)]

    @staticmethod
    def _bounds(G: nx.DiGraph) -> Dict:
        '''
        Returns
        -------
        bounds : Dict
            for each pair of nodes: join, meet, and the numbers of nodes above the join and below the meet
        '''
        up = {n: nx.ancestors(G, n) | {n} for n in G}
        down = {n: nx.descendants(G, n) | {n} for n in G}
        bounds = {}
        for a in G:
            for b in G:
                above, below = up[a] & up[b], down[a] & down[b]
                join = max(above, key=lambda n: len(up[n]), default=None)
                meet = max(below, key=lambda n: len(down[n]), default=None)
                bounds[a, b] = (join, meet, len(above), len(below))
        return bounds

    def semantic_feasibility(self, n1, n2) -> bool:
        '''
        Returns
        -------
        feasible : bool
            whether n1 → n2 agrees with the pairs mapped so far
        '''
        b1, b2 = self.bounds
        if b1[n1, n1][2:] != b2[n2, n2][2:]:
            return False
        # n1 and the bounds of n1 with every mapped node need one image each, and no two the same
        image, source = {n1: n2}, {n2: n1}
        for u, v in self.core_1.items():
            p, q = b1[n1, u], b2[n2, v]
            if p[2:] != q[2:]:
                return False
            for x, y in zip(p[:2], q[:2]):
                if image.setdefault(x, y) != y or source.setdefault(y, x) != x or self.core_1.get(x, y) != y:
                    return False
        return True


def match(lattice: nx.DiGraph, drawing: nx.DiGraph) -> Tuple[Optional[Dict], int]:
    '''
    Returns
    -------
    mapping, count : Tuple[Optional[Dict], int]
        concept → drawing node (None if the Hasse diagrams differ), and the number of matchings found
        (capped at MAX_MATCHINGS)
    '''
    if lattice.number_of_nodes() != drawing.number_of_nodes() or \
            lattice.number_of_edges() != drawing.number_of_edges():
        return None, 0
    matcher = _LatticeMatcher(lattice, drawing)
    best, best_key, count = None, None, 0
    for mapping in matcher.isomorphisms_iter():
        count += 1
        key = _disorder(mapping, lattice, drawing)
        if best_key is None or sum(key) < sum(best_key):
            best, best_key = dict(mapping), key
        if count >= MAX_MATCHINGS:
            break
    return best, count


_LATEX = {
    '\\': r'\textbackslash{}', '#': r'\#', '%': r'\%', '&': r'\&', '_': r'\_', '{': r'\{', '}': r'\}',
    '~': r'\textasciitilde{}', '^': r'\textasciicircum{}', '$': r'\$',
    '∈': r'$\in$', '<': r'$<$', '>': r'$>$', '|': r'$|$', '≤': r'$\leq$', '≥': r'$\geq$',
}
# macros in names that are already LaTeX math, replaced by ones node-labeling's preamble (amsmath only) can set
_MACROS = [
    (re.compile(r'\\BV(?![A-Za-z])'), r'\\mathrm{BV}'),
    (re.compile(r'\\powerset(?![A-Za-z])'), r'\\mathcal{P}'),
    (re.compile(r'\\mathbb(?![A-Za-z])'), r'\\mathbf'),
]


def latex_safe(name: str) -> str:
    '''
    Parameters
    ----------
    name : str
        object or attribute name

    Returns
    -------
    text : str
        the name with LaTeX special characters escaped (`>=` / `<=` as math). A name with `$` is taken as LaTeX
        already and kept, except for macros the preamble lacks (`\\BV`, `\\powerset`, `\\mathbb`, see `_MACROS`)
    '''
    if '$' in name:
        for pattern, replacement in _MACROS:
            name = pattern.sub(replacement, name)
        return name
    name = name.replace('>=', '≥').replace('<=', '≤')
    return ''.join(_LATEX.get(c, c) for c in name)


def label_drawing(context: Context, drawing: nx.DiGraph) -> Tuple[nx.DiGraph, int]:
    '''
    Returns
    -------
    labeled, count : Tuple[nx.DiGraph, int]
        the drawing with `extent` / `intent` on the nodes that introduce objects / attributes, and the number of
        matchings (1 = unique)
    '''
    objects, attributes, _ = context
    lattice = concept_lattice(context)
    mapping, count = match(lattice, drawing)
    if mapping is None:
        raise ValueError(
            f'drawing ({drawing.number_of_nodes()} nodes, {drawing.number_of_edges()} edges) is not the concept '
            f'lattice ({lattice.number_of_nodes()} concepts, {lattice.number_of_edges()} cover relations)'
        )
    labeled = nx.DiGraph()
    for node in sorted(drawing.nodes):
        labeled.add_node(node, x=float(drawing.nodes[node]['x']), y=float(drawing.nodes[node]['y']))
    for concept, node in mapping.items():
        data = lattice.nodes[concept]
        if data.get('objects'):
            labeled.nodes[node]['extent'] = ';'.join(latex_safe(objects[g]) for g in data['objects'])
        if data.get('attributes'):
            labeled.nodes[node]['intent'] = ';'.join(latex_safe(attributes[a]) for a in data['attributes'])
    labeled.add_edges_from(sorted(drawing.edges))
    return labeled, count


def _key(path: Path) -> str:
    '''
    Returns
    -------
    key : str
        file name for matching contexts and drawings
    '''
    return path.stem.replace('-', '_').lower()


def main():
    parser = argparse.ArgumentParser(description='Label unlabeled lattice drawings (.graphml) from their contexts')
    parser.add_argument('contexts', type=Path, help='directory with <name>.cxt')
    parser.add_argument('drawings', type=Path, help='directory with <name>.graphml')
    parser.add_argument('out', type=Path, help='output directory')
    args = parser.parse_args()
    contexts = {_key(p): p for p in sorted(args.contexts.glob('*.cxt'))}
    args.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for path in sorted(args.drawings.glob('*.graphml')):
        cxt = contexts.get(_key(path))
        if cxt is None:
            print(f'{path.name}: no context, skipped')
            continue
        try:
            labeled, count = label_drawing(read_cxt(cxt), read_drawing(path))
        except ValueError as error:
            print(f'{path.name}: {error}')
            failed = True
            continue
        target = args.out / path.name
        nx.write_graphml(labeled, target)
        note = 'unique' if count == 1 else f'{count}{"+" if count >= MAX_MATCHINGS else ""} matchings'
        print(f'{cxt.name} + {path.name} -> {target} ({labeled.number_of_nodes()} nodes, {note})')
    drawn = {_key(p) for p in args.drawings.glob('*.graphml')}
    for stem, cxt in contexts.items():
        if stem not in drawn:
            print(f'{cxt.name}: no drawing')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
