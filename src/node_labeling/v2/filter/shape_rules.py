import numpy as np
import networkx as nx
import shapely

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Hashable, List, Optional, Tuple

from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from node_labeling.models.label_type import LabelType
from node_labeling.utils.constants import LINE_WIDTH, NODE_SIZE, OUTER_NODE_DIST, SHAPE_TOLERANCE_MM, MM_PER_UNIT
from node_labeling.utils.graph_lattice import GraphLattice
from node_labeling.v2.label.slider import Slider
from node_labeling.v2.models.label_shape import LabelShape
from node_labeling.v2.utils.shapes import translate_many

NEIGHBOR_EPS: float = 1e-6
MARKER_RADIUS: float = (np.sqrt(NODE_SIZE) / 2.0 + LINE_WIDTH / 2.0) * 25.4 / 72.0 / MM_PER_UNIT
CIRCLE_HALF_WIDTH: float = LINE_WIDTH / 2.0 * 25.4 / 72.0 / MM_PER_UNIT

@dataclass
class Obstacles:
    '''
    Fixed obstacles of the diagram (normalized units).

    Nested line diagrams (T7, `nesting`): an outer node is a disc, not a point.
    Its circle is part of the edges (so labels stay inside or outside it), it is
    not in `node_ids` (point nodes only), and an edge on its circle or ending
    there (a clipped outer edge) counts as an edge at that node (`edge_ends`).
    Inner nodes have their inner diagram's outline as hull (`hull_of`).

    Attributes
    ----------
    edges : np.ndarray
        edges of the planarized graph (LineStrings)
    edge_ends : List[Tuple[Hashable, Hashable]]
        end nodes of every edge, in the order of `edges` (a circle node stands for
        its outer node)
    edge_tree : STRtree
        spatial index over `edges`
    node_ids : List[Hashable]
        lattice nodes drawn as markers (all but the outer nodes of a nested diagram)
    node_xy : np.ndarray
        (n, 2) lattice node positions, in the order of `node_ids`
    hull : Optional[Polygon]
        polygon of the alpha shape (prepared), None if degenerate
    neighbors : Dict[Hashable, np.ndarray]
        positions of the lattice neighbors (parents and children, or the adjacent
        nodes of an undirected graph) of every node
    nesting : Optional[Nesting]
        discs of a nested line diagram, None for a plain one
    hulls : Dict[Hashable, Optional[Polygon]]
        per outer node the outline of its inner diagram (prepared)
    circle_tree : Optional[STRtree]
        index over the circles of a nested diagram: a label's pad stays off them
        (`LabelRules._edge_hits`), not only its letters with the edge clearance
    '''
    edges: np.ndarray
    edge_ends: List[Tuple[Hashable, Hashable]]
    edge_tree: STRtree
    node_ids: List[Hashable]
    node_xy: np.ndarray
    hull: Optional[Polygon]
    neighbors: Dict[Hashable, np.ndarray]
    nesting: Optional[object] = None
    hulls: Dict[Hashable, Optional[Polygon]] = None
    circle_tree: Optional[STRtree] = None

    def disc(self, nid: Hashable) -> float:
        '''
        Parameters
        ----------
        nid : Hashable
            node

        Returns
        -------
        radius : float
            disc radius of an outer node of a nested diagram, else 0
        '''
        return self.nesting.disc_of(nid) if self.nesting is not None else 0.0

    def radius(self, nid: Hashable) -> float:
        '''
        Parameters
        ----------
        nid : Hashable
            node

        Returns
        -------
        radius : float
            drawn radius of the node: its disc, else the marker
        '''
        r = self.disc(nid)
        return r if r > 0 else MARKER_RADIUS

    def region(self, nid: Hashable) -> Optional[Hashable]:
        '''
        Parameters
        ----------
        nid : Hashable
            node

        Returns
        -------
        region : Optional[Hashable]
            outer node an inner node lies in, None otherwise
        '''
        return self.nesting.region(nid) if self.nesting is not None else None

    def hull_of(self, nid: Hashable) -> Optional[Polygon]:
        '''
        Parameters
        ----------
        nid : Hashable
            node

        Returns
        -------
        hull : Optional[Polygon]
            outline of the (inner) diagram the node belongs to
        '''
        region = self.region(nid)
        return self.hull if region is None else self.hulls.get(region)

def build_obstacles(G: nx.Graph, lattice: GraphLattice, alpha_shape: List[int], nesting=None) -> Obstacles:
    '''
    Parameters
    ----------
    G : nx.Graph
        planarized graph containing normalized positions
    lattice : GraphLattice
        lattice structure
    alpha_shape : List[int]
        boundary walk of the alpha shape
    nesting : Optional[Nesting]
        discs of a nested line diagram (T7)

    Returns
    -------
    obstacles : Obstacles
        edges, nodes, hull and neighbors
    '''
    raw_ends = list(G.edges())
    edges = np.array([LineString([G.nodes[u]['pos'], G.nodes[v]['pos']]) for u, v in raw_ends], dtype=object)
    owner = lambda n: G.nodes[n].get('owner', n)
    edge_ends = [(owner(u), owner(v)) for u, v in raw_ends] if nesting is not None else raw_ends
    node_ids = [n for n in lattice.nodes if nesting is None or n not in nesting.centers]
    node_xy = np.array([G.nodes[n]['pos'] for n in node_ids], dtype=float).reshape(-1, 2)

    hull = None
    if alpha_shape:
        coords = np.array([G.nodes[n]['pos'] for n in alpha_shape])
        if np.ptp(coords[:, 0]) > 0:
            hull = Polygon(coords)
            if not hull.is_valid:
                hull = hull.buffer(0)
            shapely.prepare(hull)

    neighbors = {
        n: np.array([G.nodes[m]['pos'] for m in lattice.neighbors(n)], dtype=float).reshape(-1, 2)
        for n in lattice.nodes
    }
    hulls = {}
    if nesting is not None:
        for o, h in nesting.inner_hulls.items():
            if h is not None:
                h = h if h.is_valid else h.buffer(0)
                shapely.prepare(h)
            hulls[o] = h
    circle_tree = None
    if nesting is not None:
        circle_tree = STRtree([d.exterior for d in nesting.discs.values()])
    return Obstacles(edges, edge_ends, STRtree(edges), node_ids, node_xy, hull, neighbors, nesting, hulls, circle_tree)

class LabelRules:
    '''
    Hard constraints of one label, evaluated at many slider positions at once.
    The v1 filters on shapes instead of boxes:

    - half plane: intent labels keep their split line (`slider.split_line`:
      `HALF_PLANE_SHARE` of the letters above it) at or above the node, extent
      labels at or below (general: no restriction)
    - outer node (node within `OUTER_NODE_DIST` of the alpha shape boundary):
      the ink stays outside the alpha shape
    - nodes: no other node inside the exp shape
    - edges: no edge closer to the solid label (gaps between letters, words and
      rows closed) than the edge clearance, so no edge passes between letters
    - neighbors: the edges to the lattice neighbors stay out of the pad (soft:
      dropped by the caller if it would remove every position)
    - separation (`separation`): no edge that does not end at the node crosses
      the shortest line from the node to the letters, so no edge runs between the
      label and its node (such a label needs a binder)

    Parameters
    ----------
    obstacles : Obstacles
        fixed obstacles
    node_id : Hashable
        node of the label
    shape : LabelShape
        label shape
    label_type : LabelType
        label type
    slider : Slider
        slider of the label
    edge_clearance : float
        minimal distance between the solid label and edges (normalized units)
    separation : bool
        whether to apply the separation rule
    '''
    def __init__(self, obstacles: Obstacles, node_id: Hashable, shape: LabelShape, label_type: LabelType,
                 slider: Slider, edge_clearance: float, separation: bool = False):
        self.obstacles = obstacles
        self.node_id = node_id
        self.node = np.asarray(slider.node)
        self.shape = shape
        self.label_type = label_type
        self.slider = slider
        self.ink_clear = clearance_shape(shape, edge_clearance)
        self.separation = separation
        self.disc = obstacles.disc(node_id)
        self.hull = hull = obstacles.hull_of(node_id)
        self.outer = hull is not None and Point(slider.node).distance(hull.boundary) - self.disc <= OUTER_NODE_DIST
        others = np.array([n != node_id for n in obstacles.node_ids], dtype=bool)
        self.other_xy = obstacles.node_xy[others]
        nb = obstacles.neighbors.get(node_id, np.empty((0, 2)))
        nb = nb[np.hypot(*(nb - self.node).T) > NEIGHBOR_EPS] if len(nb) else nb
        if len(nb):
            u = (nb - self.node) / np.hypot(*(nb - self.node).T)[:, None]
            starts = self.node + NEIGHBOR_EPS * u
            self.neighbor_edges = shapely.linestrings(np.stack([starts, nb], axis=1))
        else:
            self.neighbor_edges = np.empty(0, dtype=object)

    def base_ok(self, t: np.ndarray, positions: np.ndarray) -> np.ndarray:
        '''
        Parameters
        ----------
        t : np.ndarray
            slider arc lengths
        positions : np.ndarray
            (n, 2) drawing points at t

        Returns
        -------
        ok : np.ndarray
            whether each position passes the half plane, outer node, node, edge and separation rules
        '''
        ok = self._half_plane(positions)
        idx = np.flatnonzero(ok)
        if len(idx):
            ok[idx] = ~self._edge_hits(positions[idx])
        if self.separation:
            idx = np.flatnonzero(ok)
            if len(idx):
                ok[idx] = ~self._separated(positions[idx])
        idx = np.flatnonzero(ok)
        if len(idx):
            ok[idx] = ~self._node_hits(t[idx], positions[idx])
        if self.outer:
            idx = np.flatnonzero(ok)
            if len(idx):
                ok[idx] = ~shapely.intersects(translate_many(self.shape.ink, positions[idx]), self.hull)
        return ok

    def neighbor_ok(self, t: np.ndarray, positions: np.ndarray) -> np.ndarray:
        '''
        Parameters
        ----------
        t : np.ndarray
            slider arc lengths
        positions : np.ndarray
            (n, 2) drawing points at t

        Returns
        -------
        ok : np.ndarray
            whether no edge to a lattice neighbor enters the pad
        '''
        if not len(self.neighbor_edges):
            return np.ones(len(positions), dtype=bool)
        pads = translate_many(self.shape.pad, positions)
        return ~shapely.intersects(pads[:, None], self.neighbor_edges[None, :]).any(axis=1)

    def exp_reach(self, t: np.ndarray) -> np.ndarray:
        '''
        Sweep vector of the exp shape at slider positions (see `LabelShape.exp`).

        Parameters
        ----------
        t : np.ndarray
            slider arc lengths

        Returns
        -------
        reach : np.ndarray
            (n, 2) reach vectors
        '''
        q = self.slider.local(t)
        lines = shapely.shortest_line(self.shape.ink, shapely.points(q))
        ink_pt = shapely.get_coordinates(lines).reshape(-1, 2, 2)[:, 0]
        away = ink_pt - q
        scale = np.abs(away).max(axis=1)
        scale[scale < 1e-12] = np.inf
        return self.shape.padding * away / scale[:, None]

    def _half_plane(self, positions: np.ndarray) -> np.ndarray:
        split = positions[:, 1] + self.slider.split_y
        if self.label_type == LabelType.INTENT:
            return split >= self.node[1] - 1e-9
        if self.label_type == LabelType.EXTENT:
            return split <= self.node[1] + 1e-9
        return np.ones(len(positions), dtype=bool)

    def _edge_hits(self, positions: np.ndarray) -> np.ndarray:
        hits = np.zeros(len(positions), dtype=bool)
        found = self.obstacles.edge_tree.query(translate_many(self.ink_clear, positions), predicate='intersects')
        hits[found[0]] = True
        if self.obstacles.circle_tree is not None:
            found = self.obstacles.circle_tree.query(translate_many(self.shape.pad, positions), predicate='dwithin',
                                                     distance=CIRCLE_HALF_WIDTH)
            hits[found[0]] = True
        return hits

    def _separated(self, positions: np.ndarray) -> np.ndarray:
        '''
        Whether an edge not at the label's node crosses the shortest line from the
        node to the letters (the label is read as lying beyond that edge).
        '''
        hits = np.zeros(len(positions), dtype=bool)
        lines = shapely.shortest_line(shapely.points(self.node), translate_many(self.shape.ink, positions))
        if self.disc > 0:
            # from the circle on (the inner diagram lies between the centre and the circle)
            ends = shapely.get_coordinates(lines).reshape(-1, 2, 2)[:, 1]
            d = np.maximum(np.hypot(*(ends - self.node).T), 1e-12)
            start = self.node + (ends - self.node) * (np.minimum(self.disc, d) / d)[:, None]
            lines = shapely.linestrings(np.stack([start, ends], axis=1))
        i, j = self.obstacles.edge_tree.query(lines, predicate='intersects')
        if len(i):
            other = np.array([self.node_id not in self.obstacles.edge_ends[e] for e in j], dtype=bool)
            hits[i[other]] = True
        return hits

    def _node_hits(self, t: np.ndarray, positions: np.ndarray) -> np.ndarray:
        '''
        A node X lies in exp = pad ⊕ [0, reach] iff the box spanned by X and
        X - reach meets the pad, so the exp shape is never built.
        '''
        hits = np.zeros(len(positions), dtype=bool)
        if not len(self.other_xy):
            return hits
        x0, y0, x1, y1 = self.shape.pad.bounds
        p = self.shape.padding
        lo = positions[:, None, :] + np.array([x0 - p, y0 - p])
        hi = positions[:, None, :] + np.array([x1 + p, y1 + p])
        near = ((self.other_xy[None] >= lo) & (self.other_xy[None] <= hi)).all(axis=2)
        i, j = np.nonzero(near)
        if not len(i):
            return hits
        reach = self.exp_reach(t[np.unique(i)])
        reach = reach[np.searchsorted(np.unique(i), i)]
        X = self.other_xy[j]
        Y = X - reach
        boxes = shapely.box(np.minimum(X[:, 0], Y[:, 0]), np.minimum(X[:, 1], Y[:, 1]),
                            np.maximum(X[:, 0], Y[:, 0]), np.maximum(X[:, 1], Y[:, 1]))
        pads = translate_many(self.shape.pad, positions[i])
        hit = shapely.intersects(pads, boxes)
        hits[i[hit]] = True
        return hits

@lru_cache(maxsize=None)
def clearance_shape(shape: LabelShape, clearance: float) -> BaseGeometry:
    '''
    Solid label grown by the edge clearance (`LabelShape.solid`, cached per shape),
    so edges pass neither close to the letters nor between them.

    Parameters
    ----------
    shape : LabelShape
        label shape
    clearance : float
        clearance (normalized units)

    Returns
    -------
    grown : BaseGeometry
        simplified solid label
    '''
    return shape.solid(clearance).simplify(SHAPE_TOLERANCE_MM / MM_PER_UNIT)
