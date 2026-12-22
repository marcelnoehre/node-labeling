import math

from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional, Tuple

import alphashape
import networkx as nx
import numpy as np
import shapely

from scipy.spatial import KDTree, QhullError

from shapely.geometry import LineString, Point, Polygon
from shapely.validation import make_valid

from node_labeling.topology.faces import _centroid, _shoelace
from node_labeling.topology.planarize import build_planar_graph, find_intersections
from node_labeling.utils.config import Config
from node_labeling.utils.constants import MM_PER_UNIT, TARGET_HEIGHT
from node_labeling.utils.graph_lattice import GraphLattice

CIRCLE_SEGMENTS: int = 96
PORT_MERGE: float = 1e-6

@dataclass
class Nesting:
    '''
    Geometry of a nested line diagram (T7), in normalized units.

    Outer nodes are discs of radius `radius` around their centre; their inner
    nodes and edges lie inside. In the planarized graph an outer node is an
    isolated node at its centre, its circle a ring of dummy nodes (keyed by
    their (x, y) tuple, node data `owner` = the outer node), outer edges run
    between the circles (clipped at every disc they pass, ends on the ring:
    ports). Inner nodes carry `region` = their outer node.

    Attributes
    ----------
    radius : float
        outer radius
    centers : Dict[int, Tuple[float, float]]
        outer node centres
    parent : Dict[int, int]
        outer node of every inner node
    filled : Dict[int, bool]
        whether an inner node is drawn filled
    discs : Dict[int, Polygon]
        disc of every outer node (the ring of `CIRCLE_SEGMENTS` + ports)
    face_graph : nx.Graph
        planarized graph plus one invisible edge per inner diagram from its top
        node up to its circle, so that every disc's interior is one face around its
        inner diagram (faces only, never an obstacle)
    inner_hulls : Dict[int, Optional[Polygon]]
        outline of every inner diagram (union of its faces), None without faces
    '''
    radius: float
    centers: Dict[int, Tuple[float, float]]
    parent: Dict[int, int]
    filled: Dict[int, bool]
    discs: Dict[int, Polygon]
    face_graph: nx.Graph
    inner_hulls: Dict[int, Optional[Polygon]] = field(default_factory=dict)

    def region(self, nid: Hashable) -> Optional[int]:
        '''
        Parameters
        ----------
        nid : Hashable
            node of the planarized graph

        Returns
        -------
        region : Optional[int]
            the outer node an inner node lies in, None for outer nodes
        '''
        return self.parent.get(nid)

    def disc_of(self, nid: Hashable) -> float:
        '''
        Parameters
        ----------
        nid : Hashable
            node

        Returns
        -------
        radius : float
            disc radius of an outer node, 0 for any other node
        '''
        return self.radius if nid in self.centers else 0.0

def nested_scale(lattice: GraphLattice, cfg: Config) -> float:
    '''
    Normalized units per input unit: the two closest inner nodes of one outer
    node are `cfg.nested_node_mm` apart, but the drawing (discs included) is at
    least `TARGET_HEIGHT` high, as a plain diagram.

    Parameters
    ----------
    lattice : GraphLattice
        nested line diagram
    cfg : Config
        configuration

    Returns
    -------
    scale : float
        normalized units per input unit
    '''
    R = lattice.outer_radius
    outer = lattice.outer_nodes()
    ys = [lattice.positions[n][1] for n in outer]
    scale = TARGET_HEIGHT / max(max(ys) - min(ys) + 2.0 * R, 1e-12)
    closest = np.inf
    for o in outer:
        P = np.array([lattice.positions[n] for n in lattice.inner_nodes(o)], dtype=float).reshape(-1, 2)
        if len(P) > 1:
            d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
            d = d[d > 1e-12]
            if len(d):
                closest = min(closest, float(d.min()))
    if np.isfinite(closest):
        scale = max(scale, cfg.nested_node_mm / MM_PER_UNIT / closest)
    return scale

def build_nested_graph(lattice: GraphLattice, cfg: Config) -> Tuple[nx.Graph, Nesting, List[Tuple[float, float]]]:
    '''
    Planarized and normalized graph of a nested line diagram (replaces
    `planarize` + `normalize_positions` for nested inputs).

    Parameters
    ----------
    lattice : GraphLattice
        nested line diagram
    cfg : Config
        configuration (`nested_node_mm`)

    Returns
    -------
    G : nx.Graph
        planarized graph with normalized `pos` (see `Nesting`)
    nesting : Nesting
        disc geometry
    intersections : List[Tuple[float, float]]
        edge crossings (normalized)
    '''
    scale = nested_scale(lattice, cfg)
    R = lattice.outer_radius
    outer = lattice.outer_nodes()
    raw = np.array(list(lattice.positions.values()), dtype=float)
    centers_raw = np.array([lattice.positions[o] for o in outer], dtype=float)
    lo = np.minimum(raw.min(axis=0), centers_raw.min(axis=0) - R)
    pos: Dict[Hashable, Tuple[float, float]] = {
        n: (float((x - lo[0]) * scale), float((y - lo[1]) * scale)) for n, (x, y) in lattice.positions.items()
    }
    radius = R * scale
    centers = {o: pos[o] for o in outer}
    parent = dict(lattice.parent)

    # outer edges, clipped at every disc they pass
    full = {o: Point(c).buffer(radius, quad_segs=64) for o, c in centers.items()}
    union = shapely.union_all(list(full.values()))
    ports: Dict[int, List[Tuple[float, float]]] = {o: [] for o in outer}
    pieces: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    inner_edges: List[Tuple[int, int]] = []
    for u, v in lattice.cover_relations():
        if u in parent:
            inner_edges.append((u, v))
            continue
        rest = LineString([centers[u], centers[v]]).difference(union)
        for part in getattr(rest, 'geoms', [rest]):
            if part.is_empty or part.length <= 1e-9:
                continue
            a, b = np.asarray(part.coords)[[0, -1]]
            ends = []
            for p in (a, b):
                o = min(outer, key=lambda o: abs(np.hypot(*(p - centers[o])) - radius))
                q = np.asarray(centers[o]) + (p - centers[o]) * radius / np.hypot(*(p - centers[o]))
                ports[o].append((float(q[0]), float(q[1])))
                ends.append((float(q[0]), float(q[1])))
            pieces.append((ends[0], ends[1]))

    # circles as rings of dummy nodes (top point first), ports inserted
    rings: Dict[int, List[Tuple[float, float]]] = {}
    for o, (cx, cy) in centers.items():
        angles = list(np.pi / 2 + np.linspace(0.0, 2 * np.pi, CIRCLE_SEGMENTS, endpoint=False))
        pts = [(cx + radius * np.cos(a), cy + radius * np.sin(a)) for a in angles]
        for p in ports[o]:
            if min(np.hypot(p[0] - q[0], p[1] - q[1]) for q in pts) > PORT_MERGE:
                pts.append(p)
        pts.sort(key=lambda p: (np.arctan2(p[1] - cy, p[0] - cx) - np.pi / 2) % (2 * np.pi))
        rings[o] = [(float(x), float(y)) for x, y in pts]

    def key(p: Tuple[float, float], o: int) -> Tuple[float, float]:
        # the ring vertex a port was merged into
        return min(rings[o], key=lambda q: np.hypot(p[0] - q[0], p[1] - q[1]))

    positions: Dict[Hashable, Tuple[float, float]] = dict(pos)
    owner: Dict[Hashable, int] = {}
    relations: List[Tuple[Hashable, Hashable]] = list(inner_edges)
    for o, ring in rings.items():
        for p in ring:
            positions[p] = p
            owner[p] = o
        relations += [(ring[i], ring[(i + 1) % len(ring)]) for i in range(len(ring))]
    for a, b in pieces:
        oa = min(outer, key=lambda o: np.hypot(a[0] - centers[o][0], a[1] - centers[o][1]))
        ob = min(outer, key=lambda o: np.hypot(b[0] - centers[o][0], b[1] - centers[o][1]))
        relations.append((key(a, oa), key(b, ob)))

    intersections = find_intersections(relations, positions)
    G = build_planar_graph(relations, positions, intersections)
    for n, o in owner.items():
        G.nodes[n]['owner'] = o
    for n in G.nodes:
        G.nodes[n]['region'] = parent.get(n)
    G.graph['normalized_height'] = max(p[1] for p in positions.values()) - min(p[1] for p in positions.values())
    G.graph['normalized_width'] = max(p[0] for p in positions.values()) - min(p[0] for p in positions.values())
    G.graph['norm_min_x'], G.graph['norm_min_y'] = float(lo[0]), float(lo[1])
    G.graph['norm_scale'] = scale

    face_graph = G.copy()
    for o, ring in rings.items():
        inner = [n for n in lattice.inner_nodes(o)]
        if not inner:
            continue
        sub = G.subgraph(inner)
        for comp in nx.connected_components(sub):
            topmost = max(comp, key=lambda n: (G.nodes[n]['pos'][1], -G.nodes[n]['pos'][0]))
            tx, ty = G.nodes[topmost]['pos']
            above = [p for p in ring if p[1] > ty]
            target = min(above, key=lambda p: abs(p[0] - tx)) if above else ring[0]
            face_graph.add_edge(topmost, target)

    discs = {o: Polygon(ring) for o, ring in rings.items()}
    nesting = Nesting(radius=radius, centers=centers, parent=parent,
                      filled={n: lattice.filled(n) for n in parent}, discs=discs, face_graph=face_graph)
    inter = [(float(pt.x), float(pt.y)) for _, _, pt in intersections]
    return G, nesting, inter

def inner_hulls(G: nx.Graph, nesting: Nesting, bounded_faces: List[List[Hashable]]) -> Dict[int, Optional[Polygon]]:
    '''
    Outline of every inner diagram: the union of the faces inside its disc that
    do not touch the circle (faces of the inner diagram), else the convex hull of
    its nodes if that is a polygon, else None.

    Parameters
    ----------
    G : nx.Graph
        planarized graph
    nesting : Nesting
        disc geometry
    bounded_faces : List[List[Hashable]]
        boundary walks of the bounded faces (of `nesting.face_graph`)

    Returns
    -------
    hulls : Dict[int, Optional[Polygon]]
        per outer node
    '''
    owner = nx.get_node_attributes(G, 'owner')
    polys: Dict[int, list] = {o: [] for o in nesting.centers}
    for face in bounded_faces:
        if any(n in owner for n in face):
            continue
        poly = Polygon([G.nodes[n]['pos'] for n in face])
        poly = poly if poly.is_valid else make_valid(poly)
        if poly.is_empty or poly.area <= 0:
            continue
        pt = poly.representative_point()
        for o, disc in nesting.discs.items():
            if disc.contains(pt):
                polys[o].append(poly)
                break
    hulls: Dict[int, Optional[Polygon]] = {}
    for o in nesting.centers:
        hull = None
        if polys[o]:
            union = shapely.union_all(polys[o])
            if isinstance(union, Polygon) and not union.is_empty:
                hull = Polygon(union.exterior)
        if hull is None:
            pts = [G.nodes[n]['pos'] for n, p in nesting.parent.items() if p == o]
            if len(pts) >= 3:
                cand = shapely.MultiPoint(pts).convex_hull
                hull = cand if isinstance(cand, Polygon) and cand.area > 0 else None
        hulls[o] = hull
    return hulls

def geometric_faces(G: nx.Graph) -> Tuple[List[Hashable], List[List[Hashable]], List[float], List[Tuple[float, float]]]:
    '''
    `topology.faces.extract_faces` for a straight-line planar drawing, with the
    embedding taken from the drawing (neighbours in clockwise order of their
    angle) instead of `nx.check_planarity`, whose embedding may place a block
    hanging at a cut vertex (an inner diagram tied to its circle by one edge) in
    another face than the drawing does.

    Parameters
    ----------
    G : nx.Graph
        planar straight-line drawing with normalized `pos`

    Returns
    -------
    alpha_shape, bounded_faces, areas, centroids
        as `extract_faces`
    '''
    emb = nx.PlanarEmbedding()
    data = {}
    for v in G.nodes:
        nbrs = list(G.neighbors(v))
        if not nbrs:
            continue
        x, y = G.nodes[v]['pos']
        nbrs.sort(key=lambda w: -math.atan2(G.nodes[w]['pos'][1] - y, G.nodes[w]['pos'][0] - x))
        data[v] = nbrs
    emb.set_data(data)
    visited = set()
    faces = []
    for u, v in emb.edges():
        if (u, v) in visited:
            continue
        faces.append(emb.traverse_face(u, v, mark_half_edges=visited))

    planar_nodes = list(G.nodes())
    points = np.array([G.nodes[n]['pos'] for n in planar_nodes])
    hull_poly = shapely.MultiPoint(points).convex_hull
    try:
        alpha_poly = alphashape.alphashape(points, 0.1)
    except QhullError:
        alpha_poly = None
    if isinstance(alpha_poly, Polygon) and alpha_poly.is_valid and not alpha_poly.is_empty:
        hull_poly = alpha_poly
    _, indices = KDTree(points).query(np.array(hull_poly.exterior.coords)[:-1])
    alpha_shape = [planar_nodes[i] for i in indices]

    face_areas = [(f, _shoelace(G, f)) for f in faces]
    outer_face = max(face_areas, key=lambda x: x[1])[0]
    bounded = [(f, a) for f, a in face_areas if f is not outer_face]
    bounded_faces = [f for f, _ in bounded]
    areas = [a for _, a in bounded]
    centroids = [_centroid(G, f) for f in bounded_faces]
    return alpha_shape, bounded_faces, areas, centroids
