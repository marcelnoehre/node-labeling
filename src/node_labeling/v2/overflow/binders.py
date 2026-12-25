import numpy as np
import networkx as nx
import shapely

from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional, Set, Tuple

from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree
from shapely.validation import make_valid

from node_labeling.utils.config import Config
from node_labeling.utils.constants import DOT_CLEARANCE_MM, LINE_WIDTH, MM_PER_UNIT, NODE_RADIUS, NODE_SIZE, V2_BINDER_DOT_SIZE
from node_labeling.v2.filter.shape_rules import Obstacles
from node_labeling.v2.models.binder import Binder
from node_labeling.v2.models.candidate import Candidate

ATTACH_SAMPLES: int = 32
OWN_EPS: float = 1e-6
BEND_STEP: float = 7.5
MIN_EDGE_ANGLE: float = 15.0
CONTROL_FRACTION: float = 1.0 / 3.0
MAX_ROUTE_TRIES: int = 64
DOT_RADIUS: float = np.sqrt(V2_BINDER_DOT_SIZE) / 2.0 * 25.4 / 72.0 / MM_PER_UNIT
MARKER_RADIUS: float = (np.sqrt(NODE_SIZE) / 2.0 + LINE_WIDTH / 2.0) * 25.4 / 72.0 / MM_PER_UNIT
ROUTE_ALTERNATIVES: int = 8
ROOM_MM: float = 3.0
ROOM_CURVE_MM: float = 0.75
ROOM_LENGTH: float = 0.05
ROOM_MAX_BEND: float = 22.5
ROOM_PORT: float = 0.3
ROOM_EDGES: bool = True
ROOM_CROSS_DEG: float = 30.0
PORT_SLACK_MM: float = 1.0
GAP_CLEAR: bool = True
NODE_KEEP_EPS: float = 1e-9
NODE_TIGHT_MM: float = 1.7
ROUTE_REACH_MM: float = ROOM_MM + 2.0

@dataclass
class Layout:
    '''
    Fixed context of the overflow stages: the diagram and the labels placed
    directly at their nodes.

    Attributes
    ----------
    G : nx.Graph
        planarized graph containing normalized positions
    obstacles : Obstacles
        edges, nodes, hull
    direct : List[Candidate]
        labels placed at their nodes
    ink_tree : STRtree
        index over the inks of `direct`
    pad_tree : STRtree
        index over the pads of `direct`
    body_tree : STRtree
        index over the bodies of `direct` (letters with closed gaps + edge clearance)
    gap_tree : STRtree
        index over the gaps of `direct` between letters and node (`node_gap`); empty unless `GAP_CLEAR`
    face_tree : STRtree
        index over the bounded faces
    dual : Dict[int, Set[int]]
        faces sharing an edge (-1 = outer face)
    faces_of : Dict[Hashable, Set[int]]
        faces around every node (an outer node of a nested diagram: the faces
        outside its circle that touch it)
    disc_ids : List[Hashable]
        outer nodes of a nested diagram (T7), in the order of `disc_tree`
    disc_tree : STRtree
        index over their discs (empty for a plain diagram)
    node_radius : float
        least distance of binders to other nodes (`node_keep`); `NODE_TIGHT_MM` while
        `freespace._tight` looks for a binder for a label nothing else worked for
    '''
    G: nx.Graph
    obstacles: Obstacles
    direct: List[Candidate]
    ink_tree: STRtree
    pad_tree: STRtree
    body_tree: STRtree
    gap_tree: STRtree
    face_tree: STRtree
    dual: Dict[int, Set[int]]
    faces_of: Dict[Hashable, Set[int]]
    disc_ids: List[Hashable] = field(default_factory=list)
    disc_tree: STRtree = field(default_factory=lambda: STRtree([]))
    node_radius: float = NODE_RADIUS
    _crossings: Dict[Tuple[Hashable, int], int] = field(default_factory=dict)
    _others: Dict[Hashable, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    _routes: Dict[tuple, Optional[Tuple[Binder, 'Conflicts']]] = field(default_factory=dict)

    @classmethod
    def build(cls, G: nx.Graph, obstacles: Obstacles, direct: List[Candidate],
              bounded_faces: List[List[Hashable]], alpha_shape: List[Hashable]) -> 'Layout':
        '''
        Parameters
        ----------
        G : nx.Graph
            planarized graph
        obstacles : Obstacles
            fixed obstacles
        direct : List[Candidate]
            labels placed at their nodes
        bounded_faces : List[List[Hashable]]
            boundary walk of every bounded face
        alpha_shape : List[Hashable]
            boundary walk of the alpha shape

        Returns
        -------
        layout : Layout
            context with spatial indexes and the dual graph of the faces
        '''
        inks = [c.ink for c in direct]
        pads = [c.pad for c in direct]
        bodies = [c.body for c in direct]
        gaps = [g for g in (node_gap(c, obstacles.radius(c.node_id)) for c in direct) if g is not None] if GAP_CLEAR else []
        shapely.prepare(inks + pads + bodies)
        polys = []
        for face in bounded_faces:
            poly = Polygon([G.nodes[n]['pos'] for n in face])
            polys.append(poly if poly.is_valid else make_valid(poly))
        edge_faces: Dict[frozenset, List[int]] = {}
        faces_of: Dict[Hashable, Set[int]] = {n: set() for n in G.nodes}
        for f, face in enumerate(bounded_faces):
            for i, n in enumerate(face):
                faces_of[n].add(f)
                edge_faces.setdefault(frozenset((n, face[(i + 1) % len(face)])), []).append(f)
        for n in alpha_shape:
            faces_of[n].add(-1)
        dual: Dict[int, Set[int]] = {f: set() for f in range(-1, len(bounded_faces))}
        for fs in edge_faces.values():
            fs = fs if len(fs) > 1 else fs + [-1]
            for a in fs:
                dual[a].update(b for b in fs if b != a)
        nesting = obstacles.nesting
        disc_ids, discs = [], []
        if nesting is not None:
            # an outer node starts in the faces outside its circle that touch it
            inside = {}
            for f, poly in enumerate(polys):
                pt = poly.representative_point()
                for o, disc in nesting.discs.items():
                    if disc.contains(pt):
                        inside[f] = o
                        break
            for n, data in G.nodes(data=True):
                o = data.get('owner')
                if o is not None:
                    faces_of[o] |= {f for f in faces_of[n] if inside.get(f) != o}
            disc_ids = list(nesting.discs)
            discs = [nesting.discs[o] for o in disc_ids]
            shapely.prepare(discs)
        return cls(G, obstacles, direct, STRtree(inks), STRtree(pads), STRtree(bodies), STRtree(gaps), STRtree(polys),
                   dual, faces_of, disc_ids, STRtree(discs))

    def foreign_discs(self, candidate: Candidate, geom) -> int:
        '''
        Parameters
        ----------
        candidate : Candidate
            label
        geom : BaseGeometry
            binder line or label geometry

        Returns
        -------
        count : int
            discs the geometry enters other than the disc an inner node lies in
            (a label of a disc: also its own, the binder only touches its circle);
            0 for a plain diagram
        '''
        if not self.disc_ids:
            return 0
        own = {self.obstacles.region(candidate.node_id)} - {None}
        hits = self.disc_tree.query(geom, predicate='intersects')
        return sum(1 for h in hits if self.disc_ids[h] not in own
                   and not self.disc_tree.geometries[h].exterior.touches(geom))

    def min_crossings(self, node_id: Hashable, point: Tuple[float, float]) -> int:
        '''
        Fewest edges a line from a node to a point has to cross: the distance in
        the dual graph from the faces around the node to the face of the point.

        Parameters
        ----------
        node_id : Hashable
            node
        point : Tuple[float, float]
            end point

        Returns
        -------
        crossings : int
            unavoidable edge crossings
        '''
        hit = self.face_tree.query(Point(point), predicate='within')
        target = int(hit[0]) if len(hit) else -1
        key = (node_id, target)
        if key not in self._crossings:
            start = self.faces_of.get(node_id, set())
            depth, seen, frontier = 0, set(start), set(start)
            while frontier and target not in frontier:
                frontier = {b for a in frontier for b in self.dual[a]} - seen
                seen |= frontier
                depth += 1
            self._crossings[key] = depth if target in seen else 0
        return self._crossings[key]

    def node_pos(self, node_id: Hashable) -> Tuple[float, float]:
        '''
        Parameters
        ----------
        node_id : Hashable
            node

        Returns
        -------
        pos : Tuple[float, float]
            node position
        '''
        x, y = self.G.nodes[node_id]['pos']
        return float(x), float(y)

    def other_nodes(self, node_id: Hashable) -> Tuple[np.ndarray, np.ndarray]:
        '''
        Parameters
        ----------
        node_id : Hashable
            node

        Returns
        -------
        xy, points : Tuple[np.ndarray, np.ndarray]
            positions of all other nodes, as coordinates (n, 2) and as shapely points (cached)
        '''
        if node_id not in self._others:
            obst = self.obstacles
            xy = obst.node_xy[np.array([nid != node_id for nid in obst.node_ids], dtype=bool)]
            self._others[node_id] = xy, shapely.points(xy)
        return self._others[node_id]

def near_labels(candidate: Candidate, overflow: Dict[int, Candidate], margin_mm: float) -> Dict[int, Candidate]:
    '''
    Placed overflow labels that can matter for the binders of a label at its
    position: their letters or binder reach into the box around everything a binder
    of it can cover, grown by `margin_mm`. A curve stays within a third of its chord
    (`CONTROL_FRACTION`) of its two ends.

    Parameters
    ----------
    candidate : Candidate
        overflow label at its position
    overflow : Dict[int, Candidate]
        overflow labels; those with a binder are placed
    margin_mm : float
        largest distance the caller looks at

    Returns
    -------
    near : Dict[int, Candidate]
        the other placed labels in reach
    '''
    (x, y), (nx_, ny_) = candidate.position, candidate.node_pos
    x0, y0, x1, y1 = candidate.shape.dot_ring.bounds
    x0, y0, x1, y1 = min(x0 + x, nx_), min(y0 + y, ny_), max(x1 + x, nx_), max(y1 + y, ny_)
    grow = CONTROL_FRACTION * float(np.hypot(x1 - x0, y1 - y0)) + margin_mm / MM_PER_UNIT
    x0, y0, x1, y1 = x0 - grow, y0 - grow, x1 + grow, y1 + grow
    near = {}
    for lid, other in overflow.items():
        if other.binder is None or lid == candidate.label_id:
            continue
        a0, b0, a1, b1 = other.shape.body.bounds
        c0, d0, c1, d1 = other.binder.line.bounds
        x, y = other.position
        if min(a0 + x, c0) <= x1 and max(a1 + x, c1) >= x0 and min(b0 + y, d0) <= y1 and max(b1 + y, d1) >= y0:
            near[lid] = other
    return near

def node_keep(node: Tuple[float, float], xy: np.ndarray, radius: float = NODE_RADIUS) -> np.ndarray:
    '''
    Least distance a binder from `node` keeps to other nodes (T14.1): `radius`,
    or for a node closer than that to the own node (markers drawn almost on top
    of each other) its distance to the own node, so the binder can still leave its
    node, away from the other one.

    Parameters
    ----------
    node : Tuple[float, float]
        the binder's node
    xy : np.ndarray
        (n, 2) other nodes
    radius : float
        distance to nodes that are far enough from the own one (`Layout.node_radius`)

    Returns
    -------
    keep : np.ndarray
        least distance per other node (normalized units)
    '''
    own = np.hypot(*(np.asarray(xy, dtype=float) - np.asarray(node, dtype=float)).T)
    return np.minimum(radius, own - NODE_KEEP_EPS)

def node_gap(candidate: Candidate, radius: float = MARKER_RADIUS) -> Optional[LineString]:
    '''
    Gap between a label at its node and the node (T13.11): the shortest line
    from the node centre to the letters, outside the node marker. A binder that
    crosses it runs between the label and its node.

    Parameters
    ----------
    candidate : Candidate
        label at its node
    radius : float
        drawn radius of the node (marker, or the disc of an outer node)

    Returns
    -------
    gap : Optional[LineString]
        from the marker outline to the nearest letter, None if the letters reach into the marker
    '''
    node = np.asarray(candidate.node_pos, dtype=float)
    near = np.asarray(shapely.shortest_line(Point(node), candidate.ink).coords[-1], dtype=float)
    d = float(np.hypot(*(near - node)))
    if d <= radius:
        return None
    return LineString([node + (near - node) * (radius / d), near])

def origin(candidate: Candidate, toward) -> Tuple[float, float]:
    '''
    Start of a binder: the node, or for a node drawn as a disc (outer node of a
    nested diagram) the point of its circle towards `toward`.

    Parameters
    ----------
    candidate : Candidate
        overflow label
    toward : array-like
        point the binder heads for

    Returns
    -------
    start : Tuple[float, float]
        start point
    '''
    if candidate.disc <= 0:
        return candidate.node_pos
    node = np.asarray(candidate.node_pos, dtype=float)
    d = np.asarray(toward, dtype=float) - node
    n = float(np.hypot(*d))
    if n <= 1e-12:
        return candidate.node_pos
    p = node + d * (candidate.disc / n)
    return float(p[0]), float(p[1])

def attach(candidate: Candidate) -> Binder:
    '''
    Shortest binder of an overflow label: from its node to the nearest point of
    its dot ring (ink grown by dot radius + gap). It never crosses its own label.

    Parameters
    ----------
    candidate : Candidate
        overflow label at its position

    Returns
    -------
    binder : Binder
        straight binder
    '''
    node = Point(candidate.node_pos)
    ring = candidate.dot_ring.exterior
    a = ring.interpolate(ring.project(node))
    return Binder(start=origin(candidate, (a.x, a.y)), end=(a.x, a.y))

def attach_ends(candidate: Candidate, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    '''
    `attach` for many positions of one label, end points only.

    Parameters
    ----------
    candidate : Candidate
        overflow label
    P : np.ndarray
        (n, 2) drawing points

    Returns
    -------
    starts, ends : Tuple[np.ndarray, np.ndarray]
        (n, 2) node end and label end of the shortest binder per position
    '''
    P = np.asarray(P, dtype=float).reshape(-1, 2)
    node = np.asarray(candidate.node_pos, dtype=float)
    lines = shapely.shortest_line(candidate.shape.dot_ring.exterior, shapely.points(node - P))
    ends = shapely.get_coordinates(lines).reshape(-1, 2, 2)[:, 0] + P
    if candidate.disc <= 0:
        return np.tile(node, (len(P), 1)), ends
    return np.array([origin(candidate, e) for e in ends], dtype=float).reshape(-1, 2), ends

def alternatives(candidate: Candidate, samples: int = ATTACH_SAMPLES) -> List[Binder]:
    '''
    Binders to other points of the dot ring that do not pass through the own
    label, shortest first (the first one is `attach`).

    Parameters
    ----------
    candidate : Candidate
        overflow label at its position
    samples : int
        number of ring points tried

    Returns
    -------
    binders : List[Binder]
        straight binders sorted by length
    '''
    ext = candidate.shape.dot_ring.exterior
    local = shapely.get_coordinates(shapely.line_interpolate_point(ext, np.linspace(0, 1, samples, endpoint=False), normalized=True))
    pts = local + np.asarray(candidate.position)
    node = np.asarray(candidate.node_pos)
    d = pts - node
    n = np.hypot(*d.T)
    keep = n > OWN_EPS
    pts, d, n = pts[keep], d[keep], n[keep]
    stubs = shapely.linestrings(np.stack([np.repeat(node[None], len(pts), 0), pts - d / n[:, None] * OWN_EPS], axis=1))
    ok = ~shapely.intersects(stubs, candidate.dot_ring)
    order = np.argsort(n, kind='stable')
    return [attach(candidate)] + [Binder(start=origin(candidate, (x, y)), end=(float(x), float(y))) for x, y in pts[order][ok[order]]]

@dataclass(frozen=True)
class Conflicts:
    '''
    Conflicts of one binder (Q8.2).

    Attributes
    ----------
    hard : int
        hits of other labels (strict: pads, soft: bodies = letters with closed gaps + edge clearance) and placed
        overflow labels, gaps between a label at its node and the node (`node_gap`), nodes closer than
        `Layout.node_radius` (or than they are to the own node, `node_keep`), attachment closer than `NODE_RADIUS` to a forbidden edge, a binder dot that comes closer
        than `DOT_CLEARANCE_MM` to anything (edges, node markers, letters, binders, dots); curves also:
        passing through the own label, loops, leaving the node along one of its edges
    binder_cross : int
        crossings with binders of placed overflow labels
    edge_cross : int
        crossings with edges
    edge_min : int
        edge crossings no binder from the node to the attachment can avoid
    '''
    hard: int
    binder_cross: int
    edge_cross: int
    edge_min: int = 0

    @property
    def crossings(self) -> int:
        '''
        Returns
        -------
        crossings : int
            binder crossings and avoidable edge crossings (the conflicts a curve could remove)
        '''
        return self.binder_cross + max(0, self.edge_cross - self.edge_min)

    @property
    def free(self) -> bool:
        '''
        Returns
        -------
        free : bool
            whether the binder has no conflict at all
        '''
        return self.hard == 0 and self.crossings == 0

    def acceptable(self, soft: bool, max_edge_crossings: int = -1) -> bool:
        '''
        Parameters
        ----------
        soft : bool
            soft mode allows binder crossings
        max_edge_crossings : int
            maximal number of edge crossings, -1 for no limit

        Returns
        -------
        acceptable : bool
            whether a stage may use the binder
        '''
        if self.hard or (not soft and self.binder_cross):
            return False
        return max_edge_crossings < 0 or self.edge_cross <= max_edge_crossings

RULED_OUT = Conflicts(1, 0, 0)

def conflicts(
        layout: Layout,
        lid: int,
        candidate: Candidate,
        binder: Binder,
        overflow: Dict[int, Candidate],
        soft: bool = False,
        edges: Optional[List[Tuple[Hashable, Hashable]]] = None,
        first: bool = False
) -> Conflicts:
    '''
    Count the conflicts of a binder (v1's `binding_line_valid` rules on shapes, as counts).
    The binders already placed must not cross the label either.

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id of the binder's label
    candidate : Candidate
        the label at its position
    binder : Binder
        binder to check
    overflow : Dict[int, Candidate]
        overflow labels; those with a binder count as placed
    soft : bool
        soft mode: other labels count by their bodies (letters with closed gaps + edge clearance), not their
        pads (overflow labels: exp shapes)
    edges : Optional[List[Tuple[Hashable, Hashable]]]
        edges the attachment keeps away from
    first : bool
        stop at the first hard conflict (count 1, crossings not counted), if only free of
        hard conflicts or not matters

    Returns
    -------
    conflicts : Conflicts
        hard conflicts and crossings
    '''
    line = binder.line
    hard = binder_cross = 0
    placed = [c for o, c in overflow.items() if o != lid and c.binder is not None]
    if placed:
        shapes = np.array([c.body if soft else c.exp for c in placed], dtype=object)
        lines = np.array([c.binder.line for c in placed], dtype=object)
        shapely.prepare(shapes)
        hard += int(shapely.intersects(shapes, line).sum())
        hard += int(shapely.intersects(candidate.body if soft else candidate.exp, lines).sum())
        binder_cross += int(shapely.crosses(line, lines).sum())
    if first and hard:
        return RULED_OUT

    tree = layout.body_tree if soft else layout.pad_tree
    hard += len(tree.query(line, predicate='intersects'))
    hard += len(layout.gap_tree.query(line, predicate='intersects'))
    if first and hard:
        return RULED_OUT

    obst = layout.obstacles
    xy, points = layout.other_nodes(candidate.node_id)
    if len(xy):
        hard += int((shapely.distance(line, points) < node_keep(candidate.node_pos, xy, layout.node_radius)).sum())
        if first and hard:
            return RULED_OUT

    end = Point(binder.end)
    for a, b in edges or []:
        hard += end.distance(LineString([layout.node_pos(a), layout.node_pos(b)])) < NODE_RADIUS

    hard += _dot_fault(layout, lid, candidate, binder, overflow)
    hard += layout.foreign_discs(candidate, line)
    if not binder.straight:
        hard += _curve_faults(layout, candidate, binder)
    if first and hard:
        return RULED_OUT
    edge_cross = len(obst.edge_tree.query(line, predicate='crosses'))
    edge_min = layout.min_crossings(candidate.node_id, binder.end)
    return Conflicts(int(hard), int(binder_cross), int(edge_cross), int(edge_min))

def binder_valid(
        layout: Layout,
        lid: int,
        candidate: Candidate,
        binder: Binder,
        overflow: Dict[int, Candidate],
        soft: bool = False,
        edges: Optional[List[Tuple[Hashable, Hashable]]] = None,
        max_edge_crossings: int = -1
) -> bool:
    '''
    Check a binder (v1's `binding_line_valid` on shapes): no hard conflict, no
    binder crossing unless soft, at most `max_edge_crossings` edge crossings.

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id of the binder's label
    candidate : Candidate
        the label at its position
    binder : Binder
        binder to check
    overflow : Dict[int, Candidate]
        overflow labels (those with a binder are placed)
    soft : bool
        less restrictive mode
    edges : Optional[List[Tuple[Hashable, Hashable]]]
        edges the attachment keeps away from
    max_edge_crossings : int
        maximal number of edge crossings, -1 for no limit

    Returns
    -------
    valid : bool
        whether the binder is valid
    '''
    return conflicts(layout, lid, candidate, binder, overflow, soft, edges).acceptable(soft, max_edge_crossings)

def _dot_fault(layout: Layout, lid: int, candidate: Candidate, binder: Binder, overflow: Dict[int, Candidate]) -> int:
    '''
    Whether the binder dot comes closer than `DOT_CLEARANCE_MM` to an edge, a node
    marker, the letters of another label, another binder or its dot, or the
    binder passes that close to the dot of another label.

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id of the binder's label
    candidate : Candidate
        the label at its position
    binder : Binder
        binder
    overflow : Dict[int, Candidate]
        overflow labels (those with a binder are placed)

    Returns
    -------
    fault : int
        1 if the dot touches something, else 0
    '''
    clear = DOT_CLEARANCE_MM / MM_PER_UNIT
    end = Point(binder.end)
    disc = end.buffer(DOT_RADIUS + clear)
    obst = layout.obstacles
    if len(obst.edge_tree.query(disc, predicate='intersects')):
        return 1
    if (np.hypot(*(obst.node_xy - np.asarray(binder.end)).T) < MARKER_RADIUS + DOT_RADIUS + clear).any():
        return 1
    if len(layout.ink_tree.query(disc, predicate='intersects')):
        return 1
    for o_lid, other in overflow.items():
        if o_lid == lid or other.binder is None:
            continue
        if disc.intersects(other.ink) or disc.intersects(other.binder.line):
            return 1
        if end.distance(Point(other.binder.end)) < 2 * DOT_RADIUS + clear:
            return 1
        if binder.line.distance(Point(other.binder.end)) < DOT_RADIUS + clear:
            return 1
    return 0

def _curve_faults(layout: Layout, candidate: Candidate, binder: Binder) -> int:
    '''
    Curve-only hard conflicts: a loop, passing through the own label (the part
    inside the own pad must be one piece ending at the dot), leaving the node at
    less than `MIN_EDGE_ANGLE` to one of its edges.

    Parameters
    ----------
    layout : Layout
        fixed context
    candidate : Candidate
        the label at its position
    binder : Binder
        curved binder

    Returns
    -------
    faults : int
        number of faults
    '''
    line = binder.line
    faults = int(not line.is_simple)
    inside = line.intersection(candidate.pad)
    faults += inside.geom_type != 'LineString' or inside.is_empty
    tangent = binder.start_tangent
    node = np.asarray(binder.start)
    G = layout.G
    for nb in G.neighbors(candidate.node_id):
        d = np.asarray(G.nodes[nb]['pos']) - node
        n = np.linalg.norm(d)
        if n > 0 and np.degrees(np.arccos(np.clip(np.dot(tangent, d / n), -1.0, 1.0))) < MIN_EDGE_ANGLE:
            faults += 1
            break
    return faults

def curve(candidate: Candidate, alpha: float, beta: float, end: Optional[np.ndarray] = None) -> Binder:
    '''
    Cubic binder leaving the node at `alpha` and arriving at the label at `beta`
    (degrees, relative to the chord; same sign = one bend, opposite signs = S).
    The control points sit `CONTROL_FRACTION` of the chord along the end
    directions. The attachment is the dot ring point nearest to the second
    control point, so the curve arrives from outside (one re-pick), or `end`.

    Parameters
    ----------
    candidate : Candidate
        overflow label at its position
    alpha : float
        leaving angle at the node
    beta : float
        arriving angle at the label
    end : Optional[np.ndarray]
        fixed attachment (a dot ring point), None: as above

    Returns
    -------
    binder : Binder
        curved binder
    '''
    p0 = np.asarray(candidate.node_pos, dtype=float)
    ring = candidate.dot_ring.exterior

    def controls(p3: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p0 = np.asarray(origin(candidate, p3), dtype=float)
        chord = p3 - p0
        length = np.linalg.norm(chord)
        u = chord / length if length > 0 else np.array([1.0, 0.0])
        return p0 + CONTROL_FRACTION * length * _rotate(u, alpha), p3 - CONTROL_FRACTION * length * _rotate(u, -beta)

    if end is None:
        p3 = np.asarray(attach(candidate).end)
        _, p2 = controls(p3)
        a = ring.interpolate(ring.project(Point(p2)))
        p3 = np.array([a.x, a.y])
    else:
        p3 = np.asarray(end, dtype=float)
    p1, p2 = controls(p3)
    return Binder(start=origin(candidate, p3), end=(float(p3[0]), float(p3[1])),
                  controls=((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1]))))

def curve_angles(binder: Binder) -> Tuple[float, float]:
    '''
    Parameters
    ----------
    binder : Binder
        binder

    Returns
    -------
    alpha, beta : Tuple[float, float]
        leaving and arriving angle in degrees relative to the chord (0, 0 for straight binders; routed paths:
        their first and last segment)
    '''
    if binder.straight:
        return 0.0, 0.0
    p0, p3 = np.asarray(binder.start), np.asarray(binder.end)
    inner = binder.knots if binder.routed else binder.controls
    p1, p2 = np.asarray(inner[0]), np.asarray(inner[-1])
    chord = p3 - p0
    return _signed_angle(chord, p1 - p0), _signed_angle(p3 - p2, chord)

def binder_cost(binder: Binder, cfg: Config) -> float:
    '''
    Cost of a binder (Q8.3): length · `w_binder` + bend (radians) · `w_binder_bend`,
    + `w_binder_s` for S-curves.

    Parameters
    ----------
    binder : Binder
        binder
    cfg : Config
        configuration

    Returns
    -------
    cost : float
        binder cost
    '''
    cost = binder.length * cfg.w_binder + np.radians(binder.bend) * cfg.w_binder_bend
    return cost + (cfg.w_binder_s if binder.kind == 's' else 0.0)

def route(
        layout: Layout,
        lid: int,
        candidate: Candidate,
        overflow: Dict[int, Candidate],
        cfg: Config,
        soft: bool = False,
        edges: Optional[List[Tuple[Hashable, Hashable]]] = None,
        max_edge_crossings: int = -1,
        other_attachments: bool = True,
        any_binder: bool = False,
        allow_binder_crossings: bool = True,
        attachment_slack: float = np.inf
) -> Optional[Tuple[Binder, Conflicts]]:
    '''
    Best binder of an overflow label at its position (T8.2).

    The shortest straight binder is used if it has no conflict (then see
    `_roomier`). Otherwise the
    options are tried cheapest first (by a lower bound of their cost): straight
    binders to `ROUTE_ALTERNATIVES` other dot ring points, one-bend curves (bend in
    steps of `BEND_STEP` up to `cfg.max_binder_bend`, both sides; symmetric and
    two asymmetric ones per step), symmetric S-curves. The best one
    has the fewest hard conflicts, then the fewest crossings, then the lowest cost;
    a straight binder wins ties. The search stops once a conflict-free option is
    found and no cheaper one is left, or after `MAX_ROUTE_TRIES` options.

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id
    candidate : Candidate
        overflow label at its position
    overflow : Dict[int, Candidate]
        overflow labels (those with a binder are placed)
    cfg : Config
        configuration (curved binders, bend cap, costs)
    soft, edges, max_edge_crossings
        stage rules (see `Conflicts.acceptable`)
    other_attachments : bool
        whether straight binders to other dot ring points are options
    any_binder : bool
        return the best option even if none is acceptable
    allow_binder_crossings : bool
        whether crossings with other binders are acceptable (soft mode allows them otherwise)
    attachment_slack : float
        other attachment points only if their straight binder is at most this much longer than the shortest

    Returns
    -------
    route : Optional[Tuple[Binder, Conflicts]]
        best acceptable binder with its conflicts, None if no option is acceptable (unless `any_binder`)
    '''
    overflow = near_labels(candidate, overflow, ROUTE_REACH_MM)
    if edges is None:
        # the overflow stage asks for the same binder again and again (rounds, passes, fallbacks) while only labels out
        # of reach moved
        key = (lid, candidate.shape, candidate.position, soft, max_edge_crossings, other_attachments, any_binder,
               allow_binder_crossings, attachment_slack, layout.node_radius,
               tuple((o, c.shape, c.position, c.binder) for o, c in sorted(overflow.items())))
        if key not in layout._routes:
            layout._routes[key] = _route(layout, lid, candidate, overflow, cfg, soft, edges, max_edge_crossings, other_attachments,
                                         any_binder, allow_binder_crossings, attachment_slack)
        return layout._routes[key]
    return _route(layout, lid, candidate, overflow, cfg, soft, edges, max_edge_crossings, other_attachments, any_binder,
                  allow_binder_crossings, attachment_slack)

def _route(
        layout: Layout,
        lid: int,
        candidate: Candidate,
        overflow: Dict[int, Candidate],
        cfg: Config,
        soft: bool,
        edges: Optional[List[Tuple[Hashable, Hashable]]],
        max_edge_crossings: int,
        other_attachments: bool,
        any_binder: bool,
        allow_binder_crossings: bool,
        attachment_slack: float
) -> Optional[Tuple[Binder, Conflicts]]:
    '''
    `route` with the overflow labels in reach only, not cached.
    '''
    straight = attach(candidate)
    found = [(straight, conflicts(layout, lid, candidate, straight, overflow, soft, edges))]
    if found[0][1].free:
        return _roomier(layout, lid, candidate, overflow, cfg, found[0], soft, edges, max_edge_crossings, allow_binder_crossings)

    near = [b for b in alternatives(candidate)[1:] if b.length <= straight.length + attachment_slack] if other_attachments else []
    options = [(b.length * cfg.w_binder, 0, i, lambda b=b: b) for i, b in enumerate(near[:ROUTE_ALTERNATIVES])]
    if cfg.curved_binders:
        base = straight.length * cfg.w_binder
        levels = np.arange(BEND_STEP, cfg.max_binder_bend + 1e-9, BEND_STEP)
        for b in levels:
            bound = base + np.radians(b) * cfg.w_binder_bend
            for side in (1, -1):
                for a1, b1 in ((b, b), (b, b / 2), (b / 2, b)):
                    options.append((bound, 1, len(options), lambda a1=a1, b1=b1, side=side: curve(candidate, side * a1, side * b1)))
                options.append((bound + cfg.w_binder_s, 2, len(options), lambda b=b, side=side: curve(candidate, side * b, -side * b)))
    options.sort(key=lambda o: o[:3])

    def key(item: Tuple[Binder, Conflicts]):
        b, c = item
        return (c.hard, c.crossings, binder_cost(b, cfg), not b.straight)

    best_free = None
    for bound, _, _, make in options[:MAX_ROUTE_TRIES]:
        if best_free is not None and bound >= binder_cost(best_free, cfg):
            break
        b = make()
        c = conflicts(layout, lid, candidate, b, overflow, soft, edges, first=not any_binder)
        found.append((b, c))
        if c.free and (best_free is None or binder_cost(b, cfg) < binder_cost(best_free, cfg)):
            best_free = b
    usable = [item for item in found if item[1].acceptable(soft, max_edge_crossings)
              and (allow_binder_crossings or not item[1].binder_cross)]
    if usable:
        return _roomier(layout, lid, candidate, overflow, cfg, min(usable, key=key), soft, edges, max_edge_crossings, allow_binder_crossings)
    return min(found, key=key) if any_binder else None

def natural_port(candidate: Candidate) -> np.ndarray:
    '''
    The attachment a reader expects (8 positions, as v1's label positions): the
    node's place relative to the bounding box of the letters picks a corner
    (node beyond two sides) or the middle of a side (node beyond one side), and
    the port is the dot ring point nearest to it. A node over the letters' box
    (only possible inside a row gap) picks the side it is nearest to.

    Parameters
    ----------
    candidate : Candidate
        overflow label at its position

    Returns
    -------
    port : np.ndarray
        (2,) point on the dot ring
    '''
    x0, y0, x1, y1 = candidate.ink.bounds
    nx_, ny_ = candidate.node_pos
    col = 0 if nx_ < x0 else 2 if nx_ > x1 else 1
    row = 0 if ny_ < y0 else 2 if ny_ > y1 else 1
    if col == 1 and row == 1:
        d = [nx_ - x0, x1 - nx_, ny_ - y0, y1 - ny_]
        col, row = [(0, 1), (2, 1), (1, 0), (1, 2)][int(np.argmin(d))]
    target = Point((x0, (x0 + x1) / 2.0, x1)[col], (y0, (y0 + y1) / 2.0, y1)[row])
    ring = candidate.dot_ring.exterior
    p = ring.interpolate(ring.project(target))
    return np.array([p.x, p.y])

def port_offset(candidate: Candidate, binder: Binder) -> float:
    '''
    Parameters
    ----------
    candidate : Candidate
        overflow label at its position
    binder : Binder
        its binder

    Returns
    -------
    offset : float
        distance of the binder dot from the natural port (`natural_port`, mm)
    '''
    return float(np.hypot(*(np.asarray(binder.end) - natural_port(candidate)))) * MM_PER_UNIT

def binder_room(layout: Layout, lid: int, candidate: Candidate, binder: Binder, overflow: Dict[int, Candidate],
                edges: bool = False) -> float:
    '''
    Free space around a binder: its distance to the letters of the other labels
    (at their nodes and placed overflow labels) and to the other node markers.
    With `edges` also to the edges that do not end at the label's node and that
    the binder does not cross; a crossed edge counts as `ROOM_MM` scaled down
    by its crossing angle below `ROOM_CROSS_DEG` (a binder that crosses at a
    flat angle runs along the edge).

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id of the binder's label
    candidate : Candidate
        the label at its position
    binder : Binder
        binder
    overflow : Dict[int, Candidate]
        overflow labels (those with a binder are placed)

    Returns
    -------
    room : float
        free space (mm)
    '''
    line = binder.line
    inks = layout.ink_tree.geometries
    d = float(shapely.distance(line, inks).min()) if len(inks) else np.inf
    for o_lid, other in overflow.items():
        if o_lid != lid and other.binder is not None:
            d = min(d, line.distance(other.ink))
    nodes = layout.obstacles.node_xy
    keep = np.hypot(*(nodes - np.asarray(candidate.node_pos)).T) > OWN_EPS
    if candidate.disc > 0:
        keep &= np.array([layout.obstacles.region(n) != candidate.node_id for n in layout.obstacles.node_ids], dtype=bool)
    nodes = nodes[keep]
    if len(nodes):
        d = min(d, float(shapely.distance(line, shapely.points(nodes)).min()) - MARKER_RADIUS)
    if edges:
        d = min(d, _edge_room(layout, candidate, line))
    return d * MM_PER_UNIT

def _edge_room(layout: Layout, candidate: Candidate, line: LineString) -> float:
    '''
    Free space of a binder towards the edges (see `binder_room`), normalized units.
    '''
    obst = layout.obstacles
    reach = ROOM_MM / MM_PER_UNIT
    d = np.inf
    for e in obst.edge_tree.query(line, predicate='dwithin', distance=reach):
        if candidate.node_id in obst.edge_ends[e]:
            continue
        edge = obst.edges[e]
        if not line.intersects(edge):
            d = min(d, line.distance(edge))
            continue
        a = np.asarray(edge.coords)
        u = (a[-1] - a[0]) / max(np.hypot(*(a[-1] - a[0])), 1e-12)
        coords = np.asarray(line.coords)
        hit = line.intersection(edge)
        for p in shapely.get_coordinates(hit):
            t = line.project(Point(p))
            i = int(np.clip(np.searchsorted(np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(coords, axis=0).T))]), t) - 1,
                            0, len(coords) - 2))
            v = coords[i + 1] - coords[i]
            v = v / max(np.hypot(*v), 1e-12)
            angle = np.degrees(np.arccos(np.clip(abs(float(np.dot(u, v))), 0.0, 1.0)))
            d = min(d, reach * min(1.0, angle / ROOM_CROSS_DEG))
    return d

def _room_score(layout: Layout, lid: int, candidate: Candidate, binder: Binder, overflow: Dict[int, Candidate], shortest: float,
                room: Optional[float] = None) -> float:
    '''
    Free space around a binder up to `ROOM_MM` (with `ROOM_EDGES` also towards
    edges, see `binder_room`), minus `ROOM_CURVE_MM` for a curve, `ROOM_LENGTH`
    per mm it is longer than the shortest binder and `ROOM_PORT` per mm its dot
    is away from the natural port (`natural_port`).

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id
    candidate : Candidate
        the label at its position
    binder : Binder
        binder
    overflow : Dict[int, Candidate]
        overflow labels
    shortest : float
        length of the shortest binder (units)
    room : Optional[float]
        free space (mm) if known; `ROOM_MM` gives an upper bound of the score

    Returns
    -------
    score : float
        larger is better (mm)
    '''
    if room is None:
        room = min(binder_room(layout, lid, candidate, binder, overflow, ROOM_EDGES), ROOM_MM)
    longer = max(binder.length - shortest, 0.0) * MM_PER_UNIT
    port = ROOM_PORT * port_offset(candidate, binder) if ROOM_PORT > 0 else 0.0
    return room - (0.0 if binder.straight else ROOM_CURVE_MM) - ROOM_LENGTH * longer - port

def _roomier(
        layout: Layout,
        lid: int,
        candidate: Candidate,
        overflow: Dict[int, Candidate],
        cfg: Config,
        best: Tuple[Binder, 'Conflicts'],
        soft: bool,
        edges: Optional[List[Tuple[Hashable, Hashable]]],
        max_edge_crossings: int,
        allow_binder_crossings: bool
) -> Tuple[Binder, 'Conflicts']:
    '''
    If the chosen binder passes another label or node (with `ROOM_EDGES` also an
    edge) closer than `ROOM_MM`, or its dot is more than `PORT_SLACK_MM` away from
    the natural port, the binder with the best `_room_score` among straight
    binders to every dot ring point and gentle curves (one bend up to
    `ROOM_MAX_BEND`) that are acceptable and have no more conflicts. The binder
    then runs in the middle between the labels it passes (largest smallest
    distance) and attaches near the natural port where it can.

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id
    candidate : Candidate
        the label at its position
    overflow : Dict[int, Candidate]
        overflow labels
    cfg : Config
        configuration (curved binders)
    best : Tuple[Binder, Conflicts]
        chosen binder with its conflicts
    soft, edges, max_edge_crossings, allow_binder_crossings
        stage rules (see `route`)

    Returns
    -------
    best : Tuple[Binder, Conflicts]
        roomiest acceptable binder
    '''
    b0, c0 = best
    if binder_room(layout, lid, candidate, b0, overflow, ROOM_EDGES) >= ROOM_MM and \
            (ROOM_PORT <= 0 or port_offset(candidate, b0) <= PORT_SLACK_MM):
        return best
    shortest = attach(candidate).length
    score = _room_score(layout, lid, candidate, b0, overflow, shortest)
    options = alternatives(candidate)[1:]
    port = natural_port(candidate) if ROOM_PORT > 0 else None
    if port is not None:
        node = np.asarray(candidate.node_pos)
        d = port - node
        n = float(np.hypot(*d))
        if n > OWN_EPS and not LineString([node, port - d / n * OWN_EPS]).intersects(candidate.dot_ring):
            options.append(Binder(start=origin(candidate, port), end=(float(port[0]), float(port[1]))))
    if cfg.curved_binders:
        for b in np.arange(BEND_STEP, ROOM_MAX_BEND + 1e-9, BEND_STEP):
            for side in (1, -1):
                for a1, b1 in ((b, b), (b, b / 2), (b / 2, b)):
                    options.append(curve(candidate, side * a1, side * b1))
                    if port is not None:
                        options.append(curve(candidate, side * a1, side * b1, port))
    for b in options:
        if not _room_score(layout, lid, candidate, b, overflow, shortest, ROOM_MM) > score + 1e-9:
            continue  # not even with full room
        c = conflicts(layout, lid, candidate, b, overflow, soft, edges, first=True)
        if not c.acceptable(soft, max_edge_crossings) or (not allow_binder_crossings and c.binder_cross):
            continue
        if (c.hard, c.crossings) > (c0.hard, c0.crossings):
            continue
        s = _room_score(layout, lid, candidate, b, overflow, shortest)
        if s > score + 1e-9:
            best, score = (b, c), s
    return best

def straighten(
        layout: Layout,
        overflow: Dict[int, Candidate],
        strict: List[int],
        cfg: Config,
        edges_of=None
) -> Dict[int, Candidate]:
    '''
    Final pass (T8.4): a curved binder becomes straight if the straight binder has
    no more conflicts (hard, then crossings) and no more binder crossings (T14.4: not
    edge crossings traded for binder crossings) in the final layout; otherwise the
    smallest bend that keeps the conflicts is used (S-curves become one bend
    where possible). A change is only made if it does not lower the binder's
    `_room_score` (curves chosen for room stay). Routed paths (T14) stay.

    Parameters
    ----------
    layout : Layout
        fixed context
    overflow : Dict[int, Candidate]
        overflow labels
    strict : List[int]
        labels placed with the strict rules (inside faces); the others use the soft rules
    cfg : Config
        configuration
    edges_of : Optional[Callable[[int], List]]
        forbidden attachment edges per strict label

    Returns
    -------
    overflow : Dict[int, Candidate]
        overflow labels with straightened binders
    '''
    for lid, c in overflow.items():
        if c.binder is None or c.binder.straight or c.binder.routed:
            continue
        soft = lid not in strict
        edges = edges_of(lid) if (edges_of and not soft) else None
        current = conflicts(layout, lid, c, c.binder, overflow, soft, edges)
        shortest = attach(c).length
        score = _room_score(layout, lid, c, c.binder, overflow, shortest)
        alpha, beta = curve_angles(c.binder)
        trials = [attach(c)]
        if c.binder.kind == 's':
            trials.append(curve(c, alpha, 0.0) if abs(alpha) >= abs(beta) else curve(c, 0.0, beta))
        trials += [curve(c, alpha * f, beta * f) for f in (0.25, 0.5, 0.75)]
        for b in trials:
            new = conflicts(layout, lid, c, b, overflow, soft, edges)
            if (new.hard, new.crossings) <= (current.hard, current.crossings) and new.acceptable(soft) \
                    and new.binder_cross <= current.binder_cross \
                    and _room_score(layout, lid, c, b, overflow, shortest) >= score - 1e-9:
                overflow[lid] = c.moved(c.position, b)
                break
    return overflow

def _rotate(u: np.ndarray, degrees: float) -> np.ndarray:
    t = np.radians(degrees)
    return np.array([u[0] * np.cos(t) - u[1] * np.sin(t), u[0] * np.sin(t) + u[1] * np.cos(t)])

def _signed_angle(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0], np.dot(u, v))))
