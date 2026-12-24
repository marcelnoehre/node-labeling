import math
import numpy as np
import shapely

from typing import Callable, Dict, Hashable, List, Optional, Tuple

from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString

from node_labeling.utils.config import Config
from node_labeling.utils.constants import DOT_CLEARANCE_MM, MM_PER_UNIT
from node_labeling.v2.models.binder import Binder
from node_labeling.v2.models.candidate import Candidate
from node_labeling.v2.overflow.binders import DOT_RADIUS, Layout, conflicts, natural_port, node_keep, route
from node_labeling.v2.utils.shapes import translate_many

PATH_STEP_MM: float = 0.5
PATH_EDGE_MM: float = 2.0
PATH_EDGE_COST: float = 6.0
PATH_ROOM_MM: float = 3.0
PATH_ROOM_COST: float = 2.0
PATH_RADIUS: float = 3.0
PATH_POSITION_STEP_MM: float = 2.0
PATH_MARGIN_MM: float = 5.0
PATH_TRIES: int = 12
PATH_SPREAD_MM: float = 6.0
PATH_PORT_COST: float = 0.5
PATH_RING_STEP_MM: float = 0.5
PATH_ENDS: int = 3
PATH_FILLET_MM: float = 5.0
PATH_FILLETS: Tuple[float, ...] = (1.0, 0.5, 0.25)
PATH_SHORTCUT_MM: float = 1.0

class PathGrid:
    '''
    Cost grid for routed binders (T14) around one node, with the cheapest path
    from the node to every cell (one Dijkstra run).

    Cells are `PATH_STEP_MM` apart. Blocked (no path may enter): other nodes
    closer than `Layout.node_radius` (`binders.node_keep`), the bodies of the labels at their nodes and of the
    placed overflow labels, the gaps between a label at its node and the node
    (`binders.node_gap`), placed binders (no crossings) and their dots
    (`DOT_RADIUS` + `DOT_CLEARANCE_MM`); every obstacle grown by half a cell
    diagonal. Cost per mm: 1, plus `PATH_EDGE_COST` · (1 − d / `PATH_EDGE_MM`)
    for a cell at distance d < `PATH_EDGE_MM` from an edge (so an edge is crossed
    at a right angle, costing about `PATH_EDGE_COST` · `PATH_EDGE_MM` mm, and a
    path does not run along an edge), plus `PATH_ROOM_COST` · (1 − d /
    `PATH_ROOM_MM`)² at distance d < `PATH_ROOM_MM` from a blocked cell (paths
    keep to the middle of a gap). Steps go to the 8 neighbours; a diagonal step
    needs both cells beside it free.

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id of the routed label
    node : Tuple[float, float]
        position of its node
    result : Dict[int, Candidate]
        overflow labels; those with a binder (other than `lid`) are obstacles
    bounds : Tuple[float, float, float, float]
        grid area (normalized units)
    region : Optional[Hashable]
        nested line diagrams: the outer node whose disc the path may cross (that of
        an inner node's label); every other disc is blocked
    '''
    def __init__(self, layout: Layout, lid: int, node: Tuple[float, float], result: Dict[int, Candidate],
                 bounds: Tuple[float, float, float, float], region: Optional[Hashable] = None):
        h = PATH_STEP_MM / MM_PER_UNIT
        x0, y0, x1, y1 = bounds
        self.h, self.x0, self.y0 = h, x0, y0
        self.nx, self.ny = int(math.ceil((x1 - x0) / h)) + 1, int(math.ceil((y1 - y0) / h)) + 1
        X, Y = np.meshgrid(x0 + h * np.arange(self.nx), y0 + h * np.arange(self.ny))
        self.X, self.Y = X, Y
        blocked = np.zeros(X.shape, dtype=bool)

        node_xy = layout.obstacles.node_xy
        others = node_xy[np.hypot(*(node_xy - np.asarray(node)).T) > 1e-9]
        self._discs(blocked, others, node_keep(node, others, layout.node_radius) + 0.5 * h)
        placed = [c for o, c in result.items() if o != lid and c.binder is not None]
        clear = DOT_CLEARANCE_MM / MM_PER_UNIT
        self._discs(blocked, np.array([c.binder.end for c in placed]).reshape(-1, 2), DOT_RADIUS + clear + 0.5 * h)
        grow = h * math.sqrt(0.5)
        geoms = [c.body for c in layout.direct] + list(layout.gap_tree.geometries)
        geoms += [c.body for c in placed] + [c.binder.line for c in placed]
        # nested line diagrams (T7): no path through a disc other than the own one
        geoms += [d for o, d in zip(layout.disc_ids, layout.disc_tree.geometries) if o != region]
        for g in geoms:
            self._fill(blocked, shapely.buffer(g, grow))
        self.src = self.cell(node)
        blocked.flat[self.src] = False
        self.blocked = blocked

        points = shapely.points(X.ravel(), Y.ravel())
        near = PATH_EDGE_MM / MM_PER_UNIT
        edges = layout.obstacles.edge_tree.geometries
        i, j = layout.obstacles.edge_tree.query(points, predicate='dwithin', distance=near)
        d_edge = np.full(X.size, np.inf)
        if len(i):
            np.minimum.at(d_edge, i, shapely.distance(points[i], edges[j]))
        edge = np.clip(1.0 - d_edge / near, 0.0, None).reshape(X.shape)
        room = ndimage.distance_transform_edt(~blocked) * PATH_STEP_MM
        self.edge = edge
        self.edge_cost = PATH_EDGE_COST * edge
        self.cost = 1.0 + self.edge_cost + PATH_ROOM_COST * np.clip(1.0 - room / PATH_ROOM_MM, 0.0, None) ** 2

        rows, cols, weights = [], [], []
        idx = np.arange(X.size).reshape(X.shape)
        free = ~blocked
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            ya, yb = slice(0, self.ny - dy), slice(dy, self.ny)
            xa, xb = (slice(0, self.nx - dx), slice(dx, self.nx)) if dx >= 0 else (slice(-dx, self.nx), slice(0, self.nx + dx))
            ok = free[ya, xa] & free[yb, xb]
            if dy and dx:
                ok &= free[ya, xb] & free[yb, xa]
            step = PATH_STEP_MM * (math.sqrt(2.0) if dy and dx else 1.0)
            rows.append(idx[ya, xa][ok])
            cols.append(idx[yb, xb][ok])
            weights.append(step * 0.5 * (self.cost[ya, xa][ok] + self.cost[yb, xb][ok]))
        graph = csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(X.size, X.size))
        self.dist, self.pred = dijkstra(graph, directed=False, indices=self.src, return_predecessors=True)

    def _window(self, x0: float, y0: float, x1: float, y1: float) -> Tuple[slice, slice]:
        i0 = max(0, int(math.floor((x0 - self.x0) / self.h)))
        i1 = min(self.nx, int(math.ceil((x1 - self.x0) / self.h)) + 1)
        j0 = max(0, int(math.floor((y0 - self.y0) / self.h)))
        j1 = min(self.ny, int(math.ceil((y1 - self.y0) / self.h)) + 1)
        return slice(j0, max(j0, j1)), slice(i0, max(i0, i1))

    def _fill(self, blocked: np.ndarray, geom) -> None:
        if geom.is_empty:
            return
        wy, wx = self._window(*geom.bounds)
        if wy.start < wy.stop and wx.start < wx.stop:
            blocked[wy, wx] |= shapely.contains_xy(geom, self.X[wy, wx], self.Y[wy, wx])

    def _discs(self, blocked: np.ndarray, centres: np.ndarray, radius) -> None:
        for (x, y), radius in zip(centres, np.broadcast_to(radius, len(centres))):
            wy, wx = self._window(x - radius, y - radius, x + radius, y + radius)
            if wy.start < wy.stop and wx.start < wx.stop:
                blocked[wy, wx] |= np.hypot(self.X[wy, wx] - x, self.Y[wy, wx] - y) < radius

    def cell(self, p) -> int:
        '''
        Parameters
        ----------
        p : array-like
            point (normalized units)

        Returns
        -------
        cell : int
            flat index of the nearest cell (clipped to the grid)
        '''
        ix = int(np.clip(round((p[0] - self.x0) / self.h), 0, self.nx - 1))
        iy = int(np.clip(round((p[1] - self.y0) / self.h), 0, self.ny - 1))
        return iy * self.nx + ix

    def cells(self, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        '''
        Parameters
        ----------
        P : np.ndarray
            (..., 2) points

        Returns
        -------
        cells : np.ndarray
            flat cell index per point
        inside : np.ndarray
            whether the point lies on the grid
        '''
        ix = np.rint((P[..., 0] - self.x0) / self.h).astype(int)
        iy = np.rint((P[..., 1] - self.y0) / self.h).astype(int)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return np.clip(iy, 0, self.ny - 1) * self.nx + np.clip(ix, 0, self.nx - 1), inside

    def cost_to(self, P: np.ndarray) -> np.ndarray:
        '''
        Parameters
        ----------
        P : np.ndarray
            (..., 2) points

        Returns
        -------
        cost : np.ndarray
            cost of the cheapest path from the node (mm), inf if unreachable, off the grid, or where a binder
            dot has no room (near an edge)
        '''
        cells, inside = self.cells(P)
        cost = np.where(inside, self.dist[cells], np.inf)
        dot = (DOT_RADIUS * MM_PER_UNIT + DOT_CLEARANCE_MM) / PATH_EDGE_MM
        return np.where(self.edge.flat[cells] > 1.0 - dot, np.inf, cost)

    def polyline(self, end: np.ndarray, node: np.ndarray) -> Optional[np.ndarray]:
        '''
        Cheapest grid path from the node to a point, shortened: from each corner
        the farthest later corner is taken whose straight connection stays off
        blocked cells and whose edge cost (the `PATH_EDGE_COST` part) is at most
        `PATH_SHORTCUT_MM` more than on the grid path between them (so edge
        crossings stay as steep and as few as on the grid path, a crossing costs
        far more; the room part only chooses the way, it does not keep corners).

        Parameters
        ----------
        end : np.ndarray
            end point (normalized units)
        node : np.ndarray
            node position

        Returns
        -------
        corners : Optional[np.ndarray]
            (k, 2) from the node to the end point, None if unreachable
        '''
        target = self.cell(end)
        if not np.isfinite(self.dist[target]):
            return None
        chain = [target]
        while chain[-1] != self.src:
            chain.append(int(self.pred[chain[-1]]))
        chain = np.array(chain[::-1])
        pts = np.stack([self.X.flat[chain], self.Y.flat[chain]], axis=1)
        step = np.hypot(*np.diff(pts, axis=0).T) * MM_PER_UNIT
        e = self.edge_cost.flat[chain]
        acc = np.concatenate([[0.0], np.cumsum(step * 0.5 * (e[1:] + e[:-1]))])
        pts[0], pts[-1] = node, end
        turn = np.ones(len(pts), dtype=bool)
        if len(pts) > 2:
            d = np.diff(pts, axis=0)
            turn[1:-1] = np.abs(d[1:, 0] * d[:-1, 1] - d[1:, 1] * d[:-1, 0]) > 1e-12
        keep = np.flatnonzero(turn)
        pts, acc = pts[keep], acc[keep]
        out, i = [0], 0
        while i < len(pts) - 1:
            best = i + 1
            for j in range(i + 2, len(pts)):
                ok, cost = self._segment(pts[i], pts[j])
                if not ok:
                    break
                if cost <= acc[j] - acc[i] + PATH_SHORTCUT_MM:
                    best = j
            out.append(best)
            i = best
        return pts[out]

    def _segment(self, a: np.ndarray, b: np.ndarray) -> Tuple[bool, float]:
        length = float(np.hypot(*(b - a)))
        n = max(2, int(math.ceil(length / (0.5 * self.h))) + 1)
        P = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
        cells, _ = self.cells(P)
        if self.blocked.flat[cells[1:-1]].any():
            return False, np.inf
        return True, float(self.edge_cost.flat[cells].mean() * length * MM_PER_UNIT)

def rounded(corners: np.ndarray, fillet: float) -> Binder:
    '''
    Binder along a polyline with rounded corners: each corner is cut back by
    up to `fillet` (at most half of each segment it shares with another corner,
    all of the first / last segment) and replaced by a cubic arc (control points at 4/3 · tan(φ/4) / tan(φ/2) of the cut from its
    ends, φ = turn angle).

    Parameters
    ----------
    corners : np.ndarray
        (k, 2) from the node to the attachment
    fillet : float
        largest cut per corner (normalized units)

    Returns
    -------
    binder : Binder
        straight for two corners, else a routed path
    '''
    corners = np.asarray(corners, dtype=float)
    start, end = tuple(map(float, corners[0])), tuple(map(float, corners[-1]))
    if len(corners) == 2:
        return Binder(start=start, end=end)
    knots: List[np.ndarray] = []
    cur = corners[0]

    def line(p: np.ndarray, q: np.ndarray):
        knots.extend([p + (q - p) / 3.0, p + 2.0 * (q - p) / 3.0, q])

    for k in range(1, len(corners) - 1):
        a, v, b = corners[k - 1], corners[k], corners[k + 1]
        la, lb = np.hypot(*(v - a)), np.hypot(*(b - v))
        u, w = (v - a) / la, (b - v) / lb
        phi = math.acos(float(np.clip(np.dot(u, w), -1.0, 1.0)))
        r = min(fillet, la if k == 1 else 0.5 * la, lb if k == len(corners) - 2 else 0.5 * lb)
        if r <= 0.0 or phi < 1e-6:
            line(cur, v)
            cur = v
            continue
        A, B = v - r * u, v + r * w
        c = 4.0 / 3.0 * math.tan(phi / 4.0) / math.tan(phi / 2.0) * r
        if np.hypot(*(A - cur)) > 1e-9:
            line(cur, A)
        knots.extend([A + c * u, B - c * w, B])
        cur = B
    if np.hypot(*(corners[-1] - cur)) > 1e-9:
        line(cur, corners[-1])
    else:
        knots[-1] = corners[-1]
    inner = tuple((float(p[0]), float(p[1])) for p in knots[:-1])
    return Binder(start=start, end=end, knots=inner)

def place_routed(
        layout: Layout,
        lid: int,
        rows: List[Candidate],
        result: Dict[int, Candidate],
        context,
        cfg: Config,
        row_cost: Callable[[Candidate, bool], float]
) -> Optional[Candidate]:
    '''
    Last fallback of `place_overflow` (T14): place a label with a routed binder.
    Positions: those of step 1 within `PATH_RADIUS` · `cfg.overflow_radius_mm` on a
    `PATH_POSITION_STEP_MM` grid that keep the label distance to the placed
    overflow labels and whose letters stay off their binders. One `PathGrid` from
    the node; a position costs its key from step 2 (without the other overflow
    labels' balance) with the closeness to the node replaced by the cheapest path
    to a dot ring point. The best positions are
    tried in order (at most `PATH_TRIES`, `PATH_SPREAD_MM` apart): first the
    binders of `binders.route` (straight or one curve, soft rules, no binder
    crossings), then for the `PATH_ENDS` cheapest ring points (path cost + `PATH_PORT_COST` per mm from
    the natural port) the grid path is shortened and rounded (`rounded`, cuts of
    `PATH_FILLET_MM` · `PATH_FILLETS`); the first binder without hard conflicts or
    binder crossings is taken. Row layouts as in `_fallback_rows`.

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id
    rows : List[Candidate]
        the label in its own row layout, then its variants (at its node, no binder)
    result : Dict[int, Candidate]
        overflow labels; those with a binder are placed
    context : _Context
        free-space context of `place_overflow`
    cfg : Config
        configuration
    row_cost : Callable[[Candidate, bool], float]
        cost of a placed label, given whether it is a row variant

    Returns
    -------
    candidate : Optional[Candidate]
        label with position and routed (or straight) binder, None if nothing fits
    '''
    if rows[0].disc > 0:
        return None  # labels of an outer node of a nested diagram (T7): not routed
    placed = [c for o, c in result.items() if o != lid and c.binder is not None]
    lines = [c.binder.line for c in placed]
    radius = PATH_RADIUS * cfg.overflow_radius_mm
    found = []
    for candidate in rows:
        P, key = context.spots(candidate, radius, PATH_POSITION_STEP_MM)
        ok = context.feasible(candidate, P, placed)
        P, key = P[ok], key[ok]
        if len(P) and lines:
            hits = np.unique(shapely.STRtree(lines).query(translate_many(candidate.shape.body, P), predicate='intersects')[0])
            P, key = np.delete(P, hits, axis=0), np.delete(key, hits)
        found.append((P, key))
    if not any(len(P) for P, _ in found):
        return None
    node = np.asarray(rows[0].node_pos, dtype=float)
    margin = PATH_MARGIN_MM / MM_PER_UNIT
    boxes = [layout.obstacles.node_xy.min(axis=0), layout.obstacles.node_xy.max(axis=0)]
    for candidate, (P, _) in zip(rows, found):
        if len(P):
            x0, y0, x1, y1 = candidate.dot_ring.bounds
            off = np.asarray(candidate.position, dtype=float)
            boxes += [P.min(axis=0) + (x0, y0) - off, P.max(axis=0) + (x1, y1) - off]
    lo, hi = np.min(boxes, axis=0) - margin, np.max(boxes, axis=0) + margin
    grid = PathGrid(layout, lid, tuple(node), result, (lo[0], lo[1], hi[0], hi[1]), layout.obstacles.region(rows[0].node_id))

    best: Optional[Tuple[float, Candidate]] = None
    for i, (candidate, (P, key)) in enumerate(zip(rows, found)):
        if not len(P):
            continue
        c = _place_one(grid, layout, lid, candidate, P, key, result, cfg)
        if c is not None and (best is None or row_cost(c, i > 0) < best[0]):
            best = (row_cost(c, i > 0), c)
    return None if best is None else best[1]

def _place_one(grid: PathGrid, layout: Layout, lid: int, candidate: Candidate, P: np.ndarray, key: np.ndarray,
               result: Dict[int, Candidate], cfg: Config) -> Optional[Candidate]:
    '''
    `place_routed` for one row layout.

    Parameters
    ----------
    grid : PathGrid
        cost grid from the label's node
    layout : Layout
        fixed context
    lid : int
        label id
    candidate : Candidate
        overflow label (at its node, no binder)
    P : np.ndarray
        (n, 2) feasible drawing points
    key : np.ndarray
        their keys (step 2 of `place_overflow`)
    result : Dict[int, Candidate]
        overflow labels; those with a binder are placed
    cfg : Config
        configuration

    Returns
    -------
    candidate : Optional[Candidate]
        the first tried position with an acceptable binder, None if none
    '''
    ring = candidate.dot_ring.exterior
    n = max(8, int(math.ceil(ring.length * MM_PER_UNIT / PATH_RING_STEP_MM)))
    ring_pts = np.array([ring.interpolate(t, normalized=True).coords[0] for t in np.linspace(0.0, 1.0, n, endpoint=False)])
    offsets = ring_pts - np.asarray(candidate.position, dtype=float)
    path = grid.cost_to(P[:, None, :] + offsets[None])
    reach = path.min(axis=1)
    ok = np.isfinite(reach)
    P, key, path, reach = P[ok], key[ok], path[ok], reach[ok]
    if not len(P):
        return None
    node = np.asarray(candidate.node_pos, dtype=float)
    close = shapely.distance(candidate.shape.ink, shapely.points(node - P)) * MM_PER_UNIT
    score = key - close + reach
    order = np.argsort(score, kind='stable')
    spread = PATH_SPREAD_MM / MM_PER_UNIT
    tried: List[np.ndarray] = []
    for k in order:
        if len(tried) >= PATH_TRIES:
            break
        p = P[k]
        if any(np.hypot(*(p - q)) < spread for q in tried):
            continue
        tried.append(p)
        c = candidate.moved(p)
        r = route(layout, lid, c, result, cfg, soft=True, allow_binder_crossings=False)
        if r is not None:
            return c.moved(p, r[0])
        port = natural_port(c)
        ends = p + offsets
        rank = path[k] + PATH_PORT_COST * np.hypot(*(ends - port).T) * MM_PER_UNIT
        body = c.body
        for e in np.argsort(rank, kind='stable')[:PATH_ENDS]:
            if not np.isfinite(rank[e]):
                break
            corners = grid.polyline(ends[e], node)
            if corners is None or (len(corners) > 2 and LineString(corners[:-1]).intersects(body)):
                continue
            for f in PATH_FILLETS:
                b = rounded(corners, f * PATH_FILLET_MM / MM_PER_UNIT)
                con = conflicts(layout, lid, c, b, result, soft=True)
                if con.acceptable(True) and not con.binder_cross:
                    return c.moved(p, b)
    return None
