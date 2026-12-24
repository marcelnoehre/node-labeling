'''
Measures of a labeled line diagram, computed from the layouts cached by `scripts/label_testset.py`.

Everything is in mm of the drawing (100 mm high) and uses only the drawn geometry: letters (glyph outlines), cover
relations (straight lines), node markers (radius `MARKER_MM`, border included) and binders. Nothing here asks either
version what it thinks of its own layout. Labels that a version could not place ("unplaced", drawn on top of their
node) are counted, but take no part in any distance or fault.

Some drawings have nodes so close that their markers overlap (down to 1.35 mm). There, a binder of one node cannot keep
off the marker of the other. A line or letter counts as running over another node only if it comes closer to it than the
label's own node does (`_too_close`).
'''
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shapely
from shapely import STRtree, from_wkt
from shapely.geometry import LineString, Point, box
from shapely.ops import polygonize, unary_union

MARKER_MM = (math.sqrt(50.0) / 2.0 + 0.5) * 25.4 / 72.0  # NODE_SIZE 50, LINE_WIDTH 1
TOUCH_MM = 1e-3


def load(results: Path, variant: str) -> Dict[Tuple[str, str], Dict]:
    '''
    Returns
    -------
    layouts : Dict[Tuple[str, str], Dict]
        (category, name) → cached layout of one variant, letters and binders as shapely geometry
    '''
    layouts = {}
    for path in sorted((results / variant).glob('*/*.json')):
        layout = json.loads(path.read_text())
        if layout['ok']:
            layout['nodes'] = {int(n): tuple(p) for n, p in layout['nodes'].items()}
            for label in layout['labels']:
                label['ink'] = from_wkt(label['ink'])
                if label['binder']:
                    label['binder']['geometry'] = LineString(label['binder']['line'])
        layouts[layout['category'], layout['name']] = layout
    return layouts


def _too_close(distances: np.ndarray, own: np.ndarray) -> np.ndarray:
    '''
    Parameters
    ----------
    distances, own : np.ndarray
        distances of the other nodes to a geometry, and to the label's own node

    Returns
    -------
    hits : np.ndarray
        nodes whose marker the geometry runs over, although it could have kept off
    '''
    return distances < np.minimum(MARKER_MM, own) - TOUCH_MM


def _proper_side(ink, node_y: float, kind: str) -> float:
    '''
    Returns
    -------
    share : float
        share of the letters (area) on the side the convention asks for: attributes above their node, objects below
    '''
    x0, y0, x1, y1 = ink.bounds
    half = box(x0 - 1, node_y, x1 + 1, max(y1, node_y) + 1) if kind == 'INTENT' else \
        box(x0 - 1, min(y0, node_y) - 1, x1 + 1, node_y)
    return ink.intersection(half).area / ink.area


def measure(layout: Dict) -> Tuple[pd.DataFrame, Dict]:
    '''
    Returns
    -------
    labels, diagram : Tuple[pd.DataFrame, Dict]
        one row per label and one record for the whole diagram (see the notebook for the definitions)
    '''
    nodes: Dict[int, Tuple[float, float]] = layout['nodes']
    ids = list(nodes)
    points = shapely.points([nodes[n] for n in ids])
    relations = [tuple(e) for e in layout['edges']]
    edges = shapely.linestrings([[nodes[u], nodes[v]] for u, v in relations])
    edge_tree = STRtree(edges)
    faces = unary_union(list(polygonize(unary_union(list(edges)))) or [LineString()])
    placed = [l for l in layout['labels'] if l['status'] != 'unplaced']
    inks = [l['ink'] for l in placed]
    ink_tree = STRtree(inks)
    binders = {i: l['binder']['geometry'] for i, l in enumerate(placed) if l['binder']}

    rows: List[Dict] = []
    for label in layout['labels']:
        ink, own = label['ink'], label['node']
        x0, y0, x1, y1 = ink.bounds
        row = dict(category=layout['category'], name=layout['name'], node=own, type=label['type'],
                   status=label['status'], text=label['text'], tex=label['tex'], rows=label['rows'],
                   width=x1 - x0, height=y1 - y0, ink_box=(x1 - x0) * (y1 - y0))
        rows.append(row)
        if label['status'] == 'unplaced':
            continue
        i = next(k for k, l in enumerate(placed) if l is label)
        others = [k for k, n in enumerate(ids) if n != own]
        node = Point(nodes[own])
        gap = shapely.shortest_line(node, ink)
        to_nodes = shapely.distance(points[others], ink) if others else np.array([np.inf])
        node_gaps = shapely.distance(points[others], node) if others else np.array([np.inf])
        to_edges = shapely.distance(edges, ink)
        to_labels = np.array([shapely.distance(ink, other) for k, other in enumerate(inks) if k != i] or [np.inf])
        row.update(
            offset=gap.length,
            foreign_node=to_nodes.min(),
            nearest_is_own=bool(gap.length <= to_nodes.min() + TOUCH_MM),
            edge_clearance=to_edges.min(),
            label_clearance=to_labels.min(),
            proper_side=np.nan if label['type'] == 'GENERAL' else _proper_side(ink, nodes[own][1], label['type']),
            inside=bool(faces.intersection(ink).area > 0.5 * ink.area),
            # faults of the letters
            on_edge=bool(to_edges.min() < TOUCH_MM),
            on_label=bool(to_labels.min() < TOUCH_MM),
            on_foreign_node=bool(_too_close(to_nodes, node_gaps).any()),
            on_own_node=bool(gap.length < MARKER_MM),
        )
        if label['status'] == 'node':
            row['separated'] = any(own not in relations[e] and gap.length > 0
                                   for e in edge_tree.query(gap, predicate='intersects'))
        else:
            line = binders[i]
            crossed = [e for e in edge_tree.query(line, predicate='intersects') if own not in relations[e]]
            row.update(
                binder=line.length,
                binder_kind=label['binder']['kind'],
                detour=line.length / max(Point(line.coords[0]).distance(Point(line.coords[-1])), 1e-9),
                binder_edges=len(crossed),
                binder_through_label=sum(1 for k in ink_tree.query(line, predicate='intersects') if k != i),
                binder_through_node=int(_too_close(shapely.distance(points[others], line), node_gaps).sum()) if others else 0,
                binder_crossings=sum(1 for k, other in binders.items() if k != i and line.crosses(other)),
            )
    frame = pd.DataFrame(rows)

    # whole diagram
    marker_box = np.array(shapely.total_bounds(points)) + np.array([-1, -1, 1, 1]) * MARKER_MM
    full = np.array(shapely.total_bounds(np.array(inks, dtype=object))) if inks else marker_box
    full = np.concatenate([np.minimum(full[:2], marker_box[:2]), np.maximum(full[2:], marker_box[2:])])
    area = lambda b: float((b[2] - b[0]) * (b[3] - b[1]))
    pairs = lambda column: int(frame[column].fillna(0).sum()) if column in frame else 0
    count = lambda column: int((frame[column] == True).sum()) if column in frame else 0  # noqa: E712 (NaN is not True)
    diagram = dict(
        category=layout['category'], name=layout['name'], n_nodes=len(ids), n_edges=len(edges),
        crossings=layout['crossings'], n_labels=len(frame),
        at_node=int((frame.status == 'node').sum()), overflow=int((frame.status == 'overflow').sum()),
        unplaced=int((frame.status == 'unplaced').sum()),
        label_on_label=sum(1 for a in range(len(inks)) for b in ink_tree.query(inks[a], predicate='intersects') if a < b),
        label_on_edge=count('on_edge'), label_on_foreign_node=count('on_foreign_node'), label_on_own_node=count('on_own_node'),
        binder_through_label=pairs('binder_through_label'), binder_through_node=pairs('binder_through_node'),
        binder_crossings=pairs('binder_crossings') // 2,
        binder_edges=pairs('binder_edges'), binder_total=float(frame.get('binder', pd.Series(dtype=float)).sum()),
        area=area(full), area_growth=area(full) / area(marker_box) - 1.0,
        runtime=layout['runtime_s'], cpu=layout['cpu_s'],
    )
    diagram['overlaps'] = sum(diagram[c] for c in OVERLAPS)
    diagram['all_at_node'] = diagram['at_node'] == diagram['n_labels']
    diagram['clean'] = diagram['overlaps'] == diagram['binder_crossings'] == diagram['unplaced'] == 0
    return frame, diagram


# something runs over letters or a node marker. Two crossing binders are counted apart (`binder_crossings`): every
# label can still be read and followed to its node, so that is the milder defect
OVERLAPS = ['label_on_label', 'label_on_edge', 'label_on_foreign_node', 'label_on_own_node',
            'binder_through_label', 'binder_through_node']


def measure_all(layouts: Dict[Tuple[str, str], Dict]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Returns
    -------
    labels, diagrams : Tuple[pd.DataFrame, pd.DataFrame]
        all labels and all diagrams of one variant (diagrams that could not be labeled are left out)
    '''
    measured = [measure(layout) for layout in layouts.values() if layout['ok']]
    return pd.concat([m[0] for m in measured], ignore_index=True), pd.DataFrame([m[1] for m in measured])


def draw(ax, layout: Dict, color: Optional[str] = None, faults: bool = True):
    '''
    Draw a cached layout (letters as outlines, no LaTeX needed). Overflow letters and binders are colored; letters with
    a fault (on an edge, a node or another label) and unplaced labels are red.
    '''
    from matplotlib.collections import LineCollection, PolyCollection
    ink_color, line_color, bad = '#191919', '#8a8a8a', '#dc3c3d'
    nodes = layout['nodes']
    frame, _ = measure(layout)
    ax.add_collection(LineCollection([[nodes[u], nodes[v]] for u, v in layout['edges']], colors=line_color, linewidths=0.5, zorder=1))
    for (_, row), label in zip(frame.iterrows(), layout['labels']):
        wrong = row.status == 'unplaced' or any(row.get(c) is True or row.get(c) == 1 for c in ('on_edge', 'on_label', 'on_foreign_node', 'on_own_node'))
        c = bad if wrong and faults else color if label['binder'] and color else ink_color
        polygons = getattr(label['ink'], 'geoms', [label['ink']])
        ax.add_collection(PolyCollection([np.asarray(p.exterior.coords) for p in polygons], facecolors=c, linewidths=0, zorder=4))
        if label['binder']:
            line = np.asarray(label['binder']['line'])
            ax.plot(line[:, 0], line[:, 1], color=color or ink_color, linewidth=0.7, zorder=3)
            end = max((line[0], line[-1]), key=lambda p: np.hypot(*(p - nodes[label['node']])))
            ax.plot(*end, 'o', color=color or ink_color, markersize=1.8, zorder=3)
    xy = np.array(list(nodes.values()))
    # markers in data units, so they keep their true size next to the letters
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Circle
    ax.add_collection(PatchCollection([Circle(p, MARKER_MM - 0.176) for p in xy], facecolors='white', edgecolors=ink_color, linewidths=0.5, zorder=5))
    ax.set_aspect('equal')
    ax.autoscale_view()
    ax.axis('off')
