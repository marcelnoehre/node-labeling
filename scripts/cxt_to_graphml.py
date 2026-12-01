'''
Draw formal contexts (.cxt) with the decompose drawing algorithm and write them as node-labeling input (.graphml).

Every concept becomes a node with its `x`/`y` from decompose's final drawing (`solve` + `layout_step`) and, as
`;`-separated strings, the objects (`extent`) and attributes (`intent`) it introduces, so each object and attribute
labels exactly one node. Nodes are numbered from the top, edges point from a concept to its lower covers.

decompose is not a dependency of node-labeling, so run the script in decompose's environment:

    uv run --project ../decompose python scripts/cxt_to_graphml.py data/*.cxt

Each `<name>.cxt` gives `<name>.graphml` next to it (or in `--out`).
'''
import argparse
from pathlib import Path

import networkx as nx

from decompose import deterministic, load_context
from decompose.pipeline import layout_step, solve


def drawing(path: Path) -> nx.DiGraph:
    '''
    Parameters
    ----------
    path : Path
        .cxt file

    Returns
    -------
    graph : nx.DiGraph
        Hasse diagram with node `x`, `y` and, where not empty, `extent` / `intent`
    '''
    context = load_context(str(path))
    final, decompositions, solved = solve(context)
    coordinates = layout_step(context, final, decompositions, solved).coordinates
    order = sorted(coordinates, key=lambda c: (-coordinates[c][1], coordinates[c][0]))
    ids = {concept: i for i, concept in enumerate(order)}
    graph = nx.DiGraph()
    for concept in order:
        x, y = coordinates[concept]
        data = {'x': float(x), 'y': float(y)}
        if concept.objects:
            data['extent'] = ';'.join(concept.objects)
        if concept.properties:
            data['intent'] = ';'.join(concept.properties)
        graph.add_node(ids[concept], **data)
    for upper in order:
        for lower in upper.lower_neighbors:
            graph.add_edge(ids[upper], ids[lower])
    return graph


def main():
    parser = argparse.ArgumentParser(description='Draw .cxt files with decompose and write node-labeling .graphml files')
    parser.add_argument('cxt', nargs='+', type=Path, help='.cxt files')
    parser.add_argument('--out', type=Path, help='output directory (default: next to each .cxt file)')
    args = parser.parse_args()
    for path in args.cxt:
        graph = drawing(path)
        target = (args.out or path.parent) / f'{path.stem}.graphml'
        target.parent.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(graph, target)
        print(f'{path} -> {target} ({graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges)')


if __name__ == '__main__':
    deterministic()
    main()
