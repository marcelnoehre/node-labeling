'''
Nested line diagram of the ESC winners (KDE blog "The Rhythm of the European Vote", https://www.kde.cs.uni-kassel.de/blogs/esc)
as node-labeling input (.graphml, nested format of T7).

The many-valued context (`data/nested/esc_winners.csv`) is the blog's table of all 50 winners (1975-2025 without
2020): voting support of four country taxonomies (Boolean), tempo in BPM and key. ConceptFlow scales it as the blog
describes: general scales for the four support attributes (outer scale), a threshold scale at 100 and 150 BPM and a
dichotomic scale minor / major (inner scale). The outer lattice is the root view of an `ExplorationBuilder`, the inner
lattice its child view of the top concept (all objects), the filled nodes are ConceptFlow's `realized_pairs`.

The drawing uses the standard (additive) coordinates of the hand-drawn poster in the blog instead of DimFlux: every
concept sits at the sum of the vectors of the attributes in its intent (y pointing down from the top concept, written
with y up). Outer vectors (`OUTER_VECTORS`) in poster units, outer circles of radius `OUTER_RADIUS`, inner vectors
(`INNER_VECTORS`) scaled by `INNER_UNIT`, the inner diagram centred in its circle (measured on the poster image).

Labels as in the poster / the interactive diagram (reduced labelling of a nested line diagram):
- outer attributes at their attribute concept in the outer lattice (`intent` of the outer node)
- inner attributes at their attribute concept in the inner lattice, in the top outer node only
- every object (its year) at its object concept: the inner node of its inner object concept inside the outer node of
  its outer object concept (`extent` of that inner node)
- `filled` = the pair (outer, inner) is realized, i.e. the image of a concept of the whole context

ConceptFlow is not a dependency of node-labeling, so run the script with it added:

    uv run --with conceptflow==0.6.3 python scripts/esc_to_graphml.py

Writes `data/nested/esc.graphml` (or `--out`). `--objects outer` puts every year at its outer object concept instead
(the outer node's `extent`), a test input for labels at the discs. `--support cultural,historical` keeps only some of
the four support attributes in the outer scale (a smaller diagram, same inner scale and objects):

    uv run --with conceptflow==0.6.3 python scripts/esc_to_graphml.py --support cultural,historical \
        --out data/nested/esc_small.graphml
'''
import argparse
from pathlib import Path

import networkx as nx
import pandas as pd

from conceptflow import ExplorationBuilder, ManyValuedContext
from conceptflow.exploration import realized_pairs
from conceptflow.preprocessing import DichotomicScale, GeneralScale, ThresholdScale

DATA = Path(__file__).resolve().parent.parent / 'data' / 'nested'
SUPPORT = ('political', 'cultural', 'historical', 'regional')

# poster coordinates: one unit = 62.5 px of the poster image, y pointing down
OUTER_VECTORS = {
    'political_support': (-5.0, 4.0),
    'cultural_support': (-2.0, 3.0),
    'historical_support': (2.0, 3.0),
    'regional_support': (5.0, 4.0),
}
INNER_VECTORS = {
    'key_mode=major': (-1.0, 1.0),
    'bpm>=100': (0.0, 1.0),
    'key_mode=minor': (1.0, 1.0),
    'bpm>=150': (0.0, 1.0),
}
OUTER_RADIUS = 0.95
INNER_UNIT = 0.4

NAMES = {
    'political_support': 'Political support',
    'cultural_support': 'Cultural support',
    'historical_support': 'Historical support',
    'regional_support': 'Regional support',
    'key_mode=major': 'Major',
    'key_mode=minor': 'Minor',
    'bpm>=100': r'$\geq 100$ BPM',
    'bpm>=150': r'$\geq 150$ BPM',
}


def lattices(csv: Path, support=SUPPORT):
    '''
    Parameters
    ----------
    csv : Path
        many-valued context (one row per winner)
    support : Sequence[str]
        support attributes of the outer scale (a subset of `SUPPORT`)

    Returns
    -------
    outer, inner : ExplorationView
        outer view (voting support) and the inner view of its top concept (tempo and key), both over all objects
    '''
    df = pd.read_csv(csv, dtype={'year': str}).set_index('year')
    mvc = ManyValuedContext.from_dataframe(df[list(support) + ['bpm', 'key_mode']])
    builder = ExplorationBuilder(mvc, algorithm='nextclosure')
    outer = builder.root(
        name='ESC winners: voting support',
        scales=[GeneralScale(kind, mapping={True: {f'{kind}_support'}, False: frozenset()},
                             attribute_order=[f'{kind}_support']) for kind in support],
    )
    inner = builder.expand(
        outer, outer.lattice.top(), name='ESC winners: tempo and key',
        scales=[ThresholdScale('bpm', thresholds=[100, 150]),
                DichotomicScale('key_mode', true_value='minor', false_value='major')],
    )
    return outer, inner


def position(view, concept, vectors):
    '''
    Returns
    -------
    x, y : Tuple[float, float]
        sum of the vectors of the concept's intent, y pointing up
    '''
    names = [view.context.attributes[m] for m in concept.intent]
    return float(sum(vectors[n][0] for n in names)), -float(sum(vectors[n][1] for n in names))


def nested_graph(outer, inner, objects_at: str = 'inner') -> nx.DiGraph:
    '''
    Parameters
    ----------
    outer, inner : ExplorationView
        outer and inner view over the same objects
    objects_at : str
        'inner': every object at its inner object concept inside its outer object
        concept (the poster); 'outer': at its outer object concept only (the outer
        node's `extent`, a test of labels at the discs)

    Returns
    -------
    graph : nx.DiGraph
        nested line diagram in the T7 graphml format
    '''
    O, I = outer.lattice, inner.lattice
    order = lambda view, lat, vec: sorted(lat.concepts, key=lambda c: (-position(view, c, vec)[1], position(view, c, vec)[0]))
    outer_concepts = order(outer, O, OUTER_VECTORS)
    inner_concepts = order(inner, I, INNER_VECTORS)
    filled = {(o.intent, i.intent) for o, i in realized_pairs(O, I)}
    objects = outer.context.objects
    outer_of = {g: O.object_concept(g).intent for g in objects}
    inner_of = {g: I.object_concept(g).intent for g in objects}
    top = O.top().intent

    ys = [position(inner, c, INNER_VECTORS)[1] for c in inner_concepts]
    mid = (max(ys) + min(ys)) / 2.0
    graph = nx.DiGraph(outer_radius=OUTER_RADIUS)
    oid = {c.intent: k for k, c in enumerate(outer_concepts)}
    for o in outer_concepts:
        x, y = position(outer, o, OUTER_VECTORS)
        data = {'x': x, 'y': y}
        attrs = [outer.context.attributes[m] for m in o.intent if O.attribute_concept(outer.context.attributes[m]) == o]
        if attrs:
            data['intent'] = ';'.join(NAMES[a] for a in attrs)
        objs = sorted(g for g in objects if outer_of[g] == o.intent)
        if objects_at == 'outer' and objs:
            data['extent'] = ';'.join(objs)
        graph.add_node(oid[o.intent], **data)
    for o in outer_concepts:
        for child in O.children(o):
            graph.add_edge(oid[o.intent], oid[child.intent])
    nid = len(outer_concepts)
    for o in outer_concepts:
        iid = {}
        for i in inner_concepts:
            x, y = position(inner, i, INNER_VECTORS)
            data = {'x': INNER_UNIT * x, 'y': INNER_UNIT * (y - mid), 'parent': oid[o.intent],
                    'filled': (o.intent, i.intent) in filled}
            if o.intent == top:
                attrs = [inner.context.attributes[m] for m in i.intent
                         if I.attribute_concept(inner.context.attributes[m]) == i]
                if attrs:
                    data['intent'] = ';'.join(NAMES[a] for a in attrs)
            objs = sorted(g for g in objects if outer_of[g] == o.intent and inner_of[g] == i.intent)
            if objects_at == 'inner' and objs:
                data['extent'] = ';'.join(objs)
            graph.add_node(nid, **data)
            iid[i.intent] = nid
            nid += 1
        for i in inner_concepts:
            for child in I.children(i):
                graph.add_edge(iid[i.intent], iid[child.intent])
    return graph


def main():
    parser = argparse.ArgumentParser(description='Nested line diagram of the ESC winners as node-labeling .graphml')
    parser.add_argument('--csv', type=Path, default=DATA / 'esc_winners.csv', help='many-valued context')
    parser.add_argument('--out', type=Path, default=DATA / 'esc.graphml', help='output file')
    parser.add_argument('--objects', choices=['inner', 'outer'], default='inner',
                        help='object labels in the inner diagrams (poster) or at the outer nodes')
    parser.add_argument('--support', default=','.join(SUPPORT),
                        help='comma-separated support attributes of the outer scale (default: all four)')
    args = parser.parse_args()
    support = [kind.strip() for kind in args.support.split(',') if kind.strip()]
    unknown = sorted(set(support) - set(SUPPORT))
    if unknown or not support:
        parser.error(f'--support takes a non-empty subset of {",".join(SUPPORT)}, not {",".join(unknown)}')
    outer, inner = lattices(args.csv, [kind for kind in SUPPORT if kind in support])
    graph = nested_graph(outer, inner, args.objects)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, args.out)
    n_outer = sum('parent' not in d for _, d in graph.nodes(data=True))
    n_filled = sum(bool(d.get('filled')) for _, d in graph.nodes(data=True))
    print(f'{args.csv} -> {args.out} ({n_outer} outer nodes, {graph.number_of_nodes() - n_outer} inner nodes, '
          f'{n_filled} filled, {graph.number_of_edges()} edges)')


if __name__ == '__main__':
    main()
