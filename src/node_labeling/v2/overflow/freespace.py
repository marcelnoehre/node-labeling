import heapq
import warnings
import numpy as np
import shapely

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Hashable, Iterable, Iterator, List, Optional, Tuple

from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from node_labeling.models.label_type import LabelType
from node_labeling.utils.config import Config
from node_labeling.utils.constants import DOT_CLEARANCE_MM, FOREIGN_NODE_MM, LINE_WIDTH, MM_PER_UNIT, NODE_GAP_MM, NODE_SIZE, OVERFLOW_EDGE_CLEARANCE_MM, PADDING_MM
from node_labeling.v2.filter.shape_rules import CIRCLE_HALF_WIDTH, clearance_shape
from node_labeling.v2.models.candidate import Candidate
from node_labeling.v2.models.label_shape import LabelShape
from node_labeling.v2.overflow.binders import (
    DOT_RADIUS, MARKER_RADIUS, NODE_TIGHT_MM, ROOM_CROSS_DEG, Conflicts, Layout, attach_ends, conflicts, route, straighten
)
from node_labeling.v2.overflow.paths import place_routed
from node_labeling.v2.utils.shapes import translate_many

FREE_STEP_MM: float = 1.0
REFINE_STEP_MM: float = 0.25
BALANCE_CAP_MM: float = 5.0
BALANCE_FRACTIONS: Tuple[float, ...] = (0.0, 0.5, 1.0)
MAX_POSITION_TRIES: int = 10
MAX_ROUNDS: int = 5
DEAD_RADIUS_MM: float = 1.0
ATTACH_SLACK_MM: float = 3.0
TIER: float = 1e6
RAY_CHUNK: int = 256
RAY_TILE_MM: float = 10.0
BOUND_CHUNK: int = 64
FEW_EDGES: int = 3
KEY_EPS: float = 1e-6
TOP_SPOTS: int = 400
BALANCE_RADIUS_MM: float = 3.0
BALANCE_STEP_MM: float = 0.5
BALANCE_PASSES: int = 2
GAP_WEIGHT: float = 2.0
GAP_TIER: float = TIER / 10.0
GAP_EPS: float = 1e-6
GAP_RETRIES: int = 3
GAP_MARGIN_MM: float = 8.0
GAP_MARGIN_DEG: float = 25.0
GAP_PROBE: float = 1e-3
BLOCKED_MM: float = 10.0
BINDER_ROOM_MM: float = 3.0
W_BINDER_ROOM: float = 1.0
INSIDE: int = -(2 ** 30)
FALLBACK_SCALES: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
FALLBACK_TRIES: int = 20
FALLBACK_SPREAD: float = 3.0
ROW_VARIANT_MM: float = 5.0
HALF_PLANE_RADIUS: float = 2.0
POSITION_EDGE_ROOM: bool = True
DISC_TIER: float = 0.5  # outside the own disc: behind the half plane (1), ahead of the gap (GAP_TIER)

@dataclass
class _Region:
    '''
    Outline of a diagram for the overflow stage: the whole drawing, or an inner
    diagram of a nested line diagram (T7).

    Attributes
    ----------
    hull : Optional[Polygon]
        outline polygon (prepared), None if degenerate
    ring : Optional[np.ndarray]
        its exterior coordinates
    ring_line : Optional[LineString]
        its exterior
    ring_t : Optional[np.ndarray]
        arc length at every ring vertex
    '''
    hull: Optional[object]
    ring: Optional[np.ndarray]
    ring_line: Optional[object]
    ring_t: Optional[np.ndarray]

    @classmethod
    def of(cls, hull) -> '_Region':
        if hull is None:
            return cls(None, None, None, None)
        ring = np.asarray(hull.exterior.coords, dtype=float)
        return cls(hull, ring, shapely.LineString(ring), np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring, axis=0).T))]))

def place_overflow(
        layout: Layout,
        overflow: Dict[int, Candidate],
        cfg: Config,
        variants: Optional[Dict[int, List[Candidate]]] = None
) -> Tuple[Dict[int, Candidate], Dict[int, List[Tuple[Candidate, float]]]]:
    '''
    Place the labels without a position at their node in the free space around
    their node (T9), then draw their binders.

    1. positions: drawing points on a `FREE_STEP_MM` grid within
       `cfg.overflow_radius_mm` of the node (doubled once if nothing fits; an
       attribute / object label with no position in its own half plane searches
       `HALF_PLANE_RADIUS` times as far and takes these positions if that finds
       one there),
       inside or outside the diagram, with the rules of the labels at their
       nodes, except that the solid label (gaps between letters closed) keeps
       `OVERFLOW_EDGE_CLEARANCE_MM` from edges (no node is next to it, so it
       must not read as an edge's label); `LABEL_DISTANCE` paddings to other
       labels, the own node marker + `NODE_GAP_MM` from the letters;
       other nodes at least `FOREIGN_NODE_MM` from the letters (Q9.6), so the
       label is not read as theirs
    2. quality, from the position alone (Q9.0): the half plane first (attribute
       labels above their node, object labels below; unless `cfg.marker_half_plane`
       is 'off', above the top / below the bottom of the node marker, of a disc
       (T7) always above its top / below its bottom; the other half plane
       only if nothing is left in the own one), then cost = closeness to the node +
       `cfg.w_overflow_balance` · crowding + `W_BINDER_ROOM` · binder crowding +
       `cfg.overflow_inside_mm` inside the diagram (all in mm). Binder crowding =
       (`BINDER_ROOM_MM` − free space around the straight binder)² /
       `BINDER_ROOM_MM` (free space: to the letters of other labels and to other
       node markers), so binders keep away from labels where there is room, but
       labels are not pushed out further than that. Crowding = Σ over the four sides of
       (`BALANCE_CAP_MM` − free space)² / `BALANCE_CAP_MM` for sides with less
       free space (to edges, other letters, node markers): a label moves away
       from a neighbour that is too close and sits in the middle of a tight gap,
       but is not pulled away from its node into open space
    3. choice: every label takes its best position; where two choices collide, the
       label that would lose more by moving keeps its position (one per round).
       Repair: if some label gets no acceptable binder (step 5), steps 3–5 run
       again binder-aware: positions whose straight binder would run through a
       label at its node cost `BLOCKED_MM` more, and choices also collide where
       their straight binders cross or one runs through the other label. Kept if
       fewer labels are left without an acceptable binder.
       Gaps: steps 3–5 run twice. The first run (keys as above) only decides
       where each label outside the diagram leaves it (its gap: the boundary segment its straight binder crosses, or
       the boundary node it starts from). The labels of one gap get evenly spaced
       targets for their centres, in their order: i / (n + 1) along the segment
       (the label centre projected onto it, so the label itself sits in the
       middle, not just its binder), or directions dividing the outside angle at
       the boundary node; each label owns
       the slot between the midpoints to its neighbours' targets and may cross
       anywhere in it `GAP_MARGIN_MM` (`GAP_MARGIN_DEG`) from the slot borders
       (`_zones`; a short slot shrinks to its target, so a single label in a short
       gap sits at its middle). From then on every position costs `GAP_WEIGHT`
       per mm the label centre lies outside its zone (for a boundary node: its
       distance from the zone's angle range); within the zone closeness decides;
       positions in another gap or inside the diagram rank `GAP_TIER` behind. The
       second run (steps 3–5 with these keys; skipped if every label already
       crosses within its zone) is kept if no label ends up worse
       (not placed, or no acceptable binder where the first run had one);
       otherwise those labels lose their targets, the targets are spread again
       and the second run repeats (at most `GAP_RETRIES` times)
    4. refinement: `BALANCE_PASSES` passes within `BALANCE_RADIUS_MM` on a
       `BALANCE_STEP_MM` grid in which the other overflow labels count for the
       balance too (so neighbours share the space), then one pass within one grid
       step on a `REFINE_STEP_MM` grid
    5. binders: straight if conflict-free (the dot may slide along its ring by up
       to `ATTACH_SLACK_MM` of binder length, e.g. to keep clear of an edge), else
       a Bézier curve (`route`), no binder crossings. If a label gets no acceptable
       binder, its position (and the positions within `DEAD_RADIUS_MM`) is dropped
       and steps 3–5 run again for all labels (at most `MAX_ROUNDS`); labels still
       without binder then try their next best positions one by one (Q9.5,
       `MAX_POSITION_TRIES`). Final straighten pass.
    6. fallback (T12.4): a label that got no position at all (all its best
       positions taken by other overflow labels), or only a binder that is not
       acceptable (step 5's last resort, e.g. through a label at its node), is
       placed alone among the placed ones (`_fallback`): search radius and grid
       step grow by `FALLBACK_SCALES`, so it may end farther from its node. A
       label with a binder keeps it if the fallback finds nothing. If nothing fits,
       up to `cfg.fallback_moves` of the placed overflow labels that block it
       most are tried one at a time (`_move_blocker`): the blocker is taken
       away, the label placed, then the blocker placed again around it (both
       with `_fallback`); of the moves where both find a place, the one that
       adds the least binder length is kept. Moves come after the plain
       fallback of all labels (in id order), so they never push aside a label
       that could be placed without one.
       Row variants (T12.3, `variants`): the fallback places the label (not a
       moved blocker) in its own row layout and in each variant
       (`_fallback_rows`) and keeps the one with the shortest binder; a variant
       must save `ROW_VARIANT_MM` of binder length (also when moves are
       compared). Steps 1–5 use the own layout only.
       Routed binders (T14, `cfg.routed_binders`): a label for which neither
       the fallback nor a move finds an acceptable binder gets a binder found
       by path finding through the diagram (`paths.place_routed`).
       Tight binders (T16): if that fails too, step 5's binder stays if it runs
       over nothing, else the routed binder and the fallback are tried once more
       with binders that pass other nodes closer (`_tight`). Only then: "could not be placed", or a warning if the binder
       of step 5 has to stay although it runs into something.

    The dot room is part of a position (step 1): the dot at the attachment
    nearest to the node keeps `DOT_CLEARANCE_MM` from edges, node markers and
    letters.

    Parameters
    ----------
    layout : Layout
        fixed context (labels at their nodes, obstacles)
    overflow : Dict[int, Candidate]
        labels without position (at their node, no binder)
    cfg : Config
        configuration
    variants : Optional[Dict[int, List[Candidate]]]
        other row layouts per label id (at their node, no binder) for step 6

    Returns
    -------
    overflow : Dict[int, Candidate]
        overflow labels with position and binder (binder None if nothing fits)
    spots : Dict[int, List[Tuple[Candidate, float]]]
        candidate positions with their cost per label (dev plots)
    '''
    context = _Context(layout, cfg)
    lids = sorted(overflow)
    spots: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for lid in lids:
        P, key = context.spots(overflow[lid], cfg.overflow_radius_mm)
        if not len(P):
            P, key = context.spots(overflow[lid], 2 * cfg.overflow_radius_mm)
        elif HALF_PLANE_RADIUS > 1.0 and overflow[lid].label_type != LabelType.GENERAL and not (key < TIER).any():
            P2, key2 = context.spots(overflow[lid], HALF_PLANE_RADIUS * cfg.overflow_radius_mm)
            if (key2 < TIER).any():
                P, key = P2, key2
        spots[lid] = (P, key)
    result, chosen, forced = _place(layout, overflow, spots, context, cfg)
    if forced:
        context.aware = True
        aware_spots = {lid: (P, key + BLOCKED_MM * context.blocked(overflow[lid], P)) for lid, (P, key) in spots.items()}
        result2, chosen2, forced2 = _place(layout, overflow, aware_spots, context, cfg)
        if len(chosen2) >= len(chosen) and len(forced2) < len(forced):
            result, chosen, forced, spots = result2, chosen2, forced2, aware_spots
        else:
            context.aware = False
    first = {lid: result[lid] for lid in chosen if lid not in forced}
    context.set_targets(first)
    for _ in range(GAP_RETRIES):
        if not any(context.gap_cost(c, np.asarray([c.position]))[0] > 0.0 for c in first.values()):
            break
        gap_spots = {lid: (P, key + context.gap_cost(overflow[lid], P)) for lid, (P, key) in spots.items()}
        result2, chosen2, forced2 = _place(layout, overflow, gap_spots, context, cfg)
        worse = [lid for lid in overflow if (lid in chosen and lid not in chosen2) or (lid in forced2 and lid not in forced)]
        if not worse:
            result, chosen, forced, spots = result2, chosen2, forced2, gap_spots
            break
        for lid in worse:
            first.pop(lid, None)
        context.targets = {}
        context.set_targets(first)
    rows = lambda lid: [overflow[lid]] + list((variants or {}).get(lid, []))
    stuck = []
    for lid in lids:
        if lid in chosen and _acceptable(conflicts(layout, lid, result[lid], result[lid].binder, result, soft=True)):
            continue
        rest = dict(result)
        rest[lid] = overflow[lid]
        found = _fallback_rows(layout, lid, rows(lid), rest, context, cfg)
        if found is None:
            stuck.append(lid)
        else:
            rest[lid] = found
            result = rest
    for lid in stuck:
        rest = dict(result)
        rest[lid] = overflow[lid]
        moved = _move_blocker(layout, lid, overflow, rest, context, cfg, rows(lid)) if cfg.fallback_moves > 0 else None
        routed = place_routed(layout, lid, rows(lid), rest, context, cfg, _row_cost) \
            if moved is None and cfg.routed_binders else None
        if moved is not None:
            result = moved
            continue
        found = routed if routed is not None else _tight(layout, lid, rows(lid), result[lid], rest, context, cfg)
        if found is not None:
            rest[lid] = found
            result = rest
        elif lid not in chosen:
            warnings.warn(f'Label {lid} ({overflow[lid].text!r}) could not be placed and is drawn at its node')
        else:
            warnings.warn(f'Label {lid} ({overflow[lid].text!r}): no binder without conflicts, it may run through a label or another node')
    result = straighten(layout, result, [], cfg)

    dev = {lid: [(overflow[lid].moved(p), float(k)) for p, k in zip(*spots[lid])] for lid in lids}
    return result, dev

def _place(
        layout: Layout,
        overflow: Dict[int, Candidate],
        spots: Dict[int, Tuple[np.ndarray, np.ndarray]],
        context: '_Context',
        cfg: Config
) -> Tuple[Dict[int, Candidate], Dict[int, int], set]:
    '''
    Steps 3–5 of `place_overflow` for given position keys.

    Parameters
    ----------
    layout : Layout
        fixed context
    overflow : Dict[int, Candidate]
        overflow labels (at their nodes)
    spots : Dict[int, Tuple[np.ndarray, np.ndarray]]
        positions and keys per label
    context : _Context
        free-space context
    cfg : Config
        configuration

    Returns
    -------
    result : Dict[int, Candidate]
        overflow labels with position and binder
    chosen : Dict[int, int]
        chosen position index per placed label
    forced : set
        labels whose binder has conflicts (no acceptable binder found)
    '''
    lids = sorted(overflow)
    chosen: Dict[int, int] = {}
    order: List[int] = []
    placed: Dict[int, Candidate] = {}
    result = dict(overflow)
    dead = {lid: np.zeros(len(spots[lid][0]), dtype=bool) for lid in lids}
    for round_ in range(MAX_ROUNDS):
        alive = {lid: np.flatnonzero(~dead[lid]) for lid in lids}
        sub = _choose(overflow, {lid: (spots[lid][0][alive[lid]], spots[lid][1][alive[lid]]) for lid in lids}, context.aware)
        chosen = {lid: int(alive[lid][i]) for lid, i in sub.items()}
        order = sorted(chosen, key=lambda lid: spots[lid][1][chosen[lid]])
        placed: Dict[int, Candidate] = {lid: overflow[lid].moved(spots[lid][0][chosen[lid]]) for lid in order}
        for radius, step in [(BALANCE_RADIUS_MM, BALANCE_STEP_MM)] * BALANCE_PASSES + [(FREE_STEP_MM, REFINE_STEP_MM)]:
            for lid in order:
                others = [c for o, c in placed.items() if o != lid]
                placed[lid] = overflow[lid].moved(context.refine(placed[lid], others, radius, step))
        result = dict(overflow)
        failed = []
        for lid in order:
            r = route(layout, lid, placed[lid], result, cfg, soft=True, attachment_slack=ATTACH_SLACK_MM / MM_PER_UNIT,
                      allow_binder_crossings=False)
            if r is None:
                failed.append(lid)
            else:
                result[lid] = placed[lid].moved(placed[lid].position, r[0])
        if not failed or round_ == MAX_ROUNDS - 1:
            break
        for lid in failed:
            P = spots[lid][0]
            dead[lid] |= np.hypot(*(P - P[chosen[lid]]).T) <= DEAD_RADIUS_MM / MM_PER_UNIT

    forced = set()
    for lid in order:
        if result[lid].binder is None:
            result[lid], ok = _with_binder(layout, lid, placed[lid], spots[lid], result, placed, context, cfg)
            if not ok:
                forced.add(lid)
    return result, chosen, forced

class _Context:
    '''
    Obstacles of the free-space search, built once: spacers of the labels at
    their nodes, edges, node markers and the hulls of their letters for the
    balance rays.
    '''
    def __init__(self, layout: Layout, cfg: Config):
        self.layout = layout
        self.cfg = cfg
        direct = layout.direct
        self.spacers = [shapely.affinity.translate(c.shape.spacer, *c.position) for c in direct]
        shapely.prepare(self.spacers)
        self.spacer_tree = STRtree(self.spacers)
        obst = layout.obstacles
        self.hull = obst.hull
        self.marker = (np.sqrt(NODE_SIZE) / 2.0 + LINE_WIDTH / 2.0) * 25.4 / 72.0 / MM_PER_UNIT
        self.keep = self.marker + NODE_GAP_MM / MM_PER_UNIT
        segs = np.array([np.asarray(e.coords) for e in obst.edges], dtype=float).reshape(-1, 2, 2)
        self.edge_xy = segs
        self.segs = np.concatenate([segs] + [_hull_segments(c) for c in direct])
        self.ring = np.asarray(self.hull.exterior.coords, dtype=float) if self.hull is not None else None
        self.ring_line = shapely.LineString(self.ring) if self.ring is not None else None
        if self.ring is not None:
            self.ring_t = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(self.ring, axis=0).T))])
        self.targets: Dict[int, Tuple[int, float, float]] = {}
        self.aware = False
        self._own: Dict[Hashable, np.ndarray] = {}
        self._positions: Dict[tuple, np.ndarray] = {}
        self._spots: Dict[tuple, Tuple[np.ndarray, np.ndarray]] = {}
        self._refined: Dict[tuple, Tuple[float, float]] = {}
        # nested line diagrams (T7): outline per inner diagram, discs
        self.nesting = obst.nesting
        self.regions: Dict[Hashable, _Region] = {None: _Region(self.hull, self.ring, self.ring_line,
                                                               self.ring_t if self.ring is not None else None)}
        if self.nesting is not None:
            for o, hull in obst.hulls.items():
                self.regions[o] = _Region.of(hull)

    def region(self, candidate: Candidate) -> '_Region':
        '''
        Parameters
        ----------
        candidate : Candidate
            label

        Returns
        -------
        region : _Region
            outline of the diagram the label's node belongs to (an inner diagram's own outline)
        '''
        return self.regions.get(self.layout.obstacles.region(candidate.node_id), self.regions[None])

    def outside_disc(self, candidate: Candidate, P: np.ndarray) -> np.ndarray:
        '''
        Parameters
        ----------
        candidate : Candidate
            label of an inner node
        P : np.ndarray
            (n, 2) drawing points

        Returns
        -------
        outside : np.ndarray
            whether the letters' centre lies outside the label's own disc (all False
            for labels of other nodes)
        '''
        o = self.layout.obstacles.region(candidate.node_id)
        if o is None or not len(P):
            return np.zeros(len(P), dtype=bool)
        M = _centres(candidate, P)
        return ~shapely.contains_xy(self.nesting.discs[o], M[:, 0], M[:, 1])

    def in_foreign_disc(self, candidate: Candidate, P: np.ndarray) -> np.ndarray:
        '''
        Parameters
        ----------
        candidate : Candidate
            label
        P : np.ndarray
            (n, 2) drawing points

        Returns
        -------
        inside : np.ndarray
            whether the letters' centre lies in a disc other than the label's own
            (labels never cross a circle: it is an edge)
        '''
        out = np.zeros(len(P), dtype=bool)
        if self.nesting is None or not len(P):
            return out
        own = self.layout.obstacles.region(candidate.node_id)
        M = _centres(candidate, P)
        for o, disc in self.nesting.discs.items():
            if o != own:
                out |= shapely.contains_xy(disc, M[:, 0], M[:, 1])
        return out

    def room(self, candidate: Candidate, P: np.ndarray, others: Optional[List[Candidate]] = None) -> np.ndarray:
        '''
        Free space around the straight binder (node to the attachment nearest to
        it) at each position: its distance to the letters of other labels, to
        other node markers and (`POSITION_EDGE_ROOM`) to edges (`_edge_room`), at
        most `BINDER_ROOM_MM`.

        Parameters
        ----------
        candidate : Candidate
            overflow label
        P : np.ndarray
            (n, 2) drawing points
        others : Optional[List[Candidate]]
            placed overflow labels

        Returns
        -------
        room : np.ndarray
            free space per position (mm)
        '''
        n = len(P)
        if not n:
            return np.zeros(0)
        cap = BINDER_ROOM_MM / MM_PER_UNIT
        node = np.asarray(candidate.node_pos, dtype=float)
        S, E = attach_ends(candidate, P)
        lines = shapely.linestrings(np.stack([S, E], axis=1))
        d = np.full(n, cap)
        i, j = self.layout.ink_tree.query(lines, predicate='dwithin', distance=cap)
        if len(i):
            np.minimum.at(d, i, shapely.distance(lines[i], self.layout.ink_tree.geometries[j]))
        for other in others or []:
            d = np.minimum(d, shapely.distance(lines, other.ink))
        nodes = self._other_nodes(candidate)
        if len(nodes):
            d = np.minimum(d, shapely.distance(lines[:, None], shapely.points(nodes)[None, :]).min(axis=1) - self.marker)
        if POSITION_EDGE_ROOM:
            d = np.minimum(d, self._edge_room(candidate, lines, E - node, cap))
        return np.clip(d, 0.0, cap) * MM_PER_UNIT

    def _edge_room(self, candidate: Candidate, lines: np.ndarray, dirs: np.ndarray, cap: float) -> np.ndarray:
        '''
        Free space of straight binders towards the edges that do not end at the
        label's node: the distance to an edge the binder does not cross; a crossed
        edge counts as `cap` scaled down by the crossing angle below
        `ROOM_CROSS_DEG` (as `binders.binder_room` with edges).
        '''
        d = np.full(len(lines), cap)
        obst = self.layout.obstacles
        B = shapely.bounds(lines)
        i, j = obst.edge_tree.query(shapely.box(B[:, 0] - cap, B[:, 1] - cap, B[:, 2] + cap, B[:, 3] + cap))
        other = ~self._own_edges(candidate.node_id)[j]
        i, j = i[other], j[other]
        # edges that lie completely on one side of the binder's carrier line, farther than `cap`
        ab = shapely.get_coordinates(lines).reshape(-1, 2, 2)[i]
        u = ab[:, 1] - ab[:, 0]
        u = u / np.maximum(np.hypot(*u.T), 1e-12)[:, None]
        w = self.edge_xy[j] - ab[:, :1]
        side = u[:, None, 0] * w[..., 1] - u[:, None, 1] * w[..., 0]
        reach = cap + 1e-9
        near = ~((side > reach).all(axis=1) | (side < -reach).all(axis=1))
        i, j = i[near], j[near]
        if not len(i):
            return d
        edges = obst.edges[j]
        gap = shapely.distance(lines[i], edges)
        cross = gap < 1e-9
        cross[cross] = shapely.intersects(lines[i[cross]], edges[cross])
        far = ~cross
        np.minimum.at(d, i[far], gap[far])
        if cross.any():
            a = shapely.get_coordinates(edges[cross]).reshape(-1, 2, 2)
            u = a[:, 1] - a[:, 0]
            v = dirs[i[cross]]
            cos = np.abs((u * v).sum(axis=1)) / np.maximum(np.hypot(*u.T) * np.hypot(*v.T), 1e-12)
            angle = np.degrees(np.arccos(np.clip(cos, 0.0, 1.0)))
            np.minimum.at(d, i[cross], cap * np.minimum(1.0, angle / ROOM_CROSS_DEG))
        return d

    def _own_edges(self, node_id: Hashable) -> np.ndarray:
        '''
        Which edges end at a node (cached).
        '''
        if node_id not in self._own:
            self._own[node_id] = np.array([node_id in ends for ends in self.layout.obstacles.edge_ends], dtype=bool)
        return self._own[node_id]

    def blocked(self, candidate: Candidate, P: np.ndarray) -> np.ndarray:
        '''
        Whether the straight binder (node to the attachment nearest to it) would
        run through a label at its node (its solid body) or between such a label
        and its node (`binders.node_gap`) at each position.

        Parameters
        ----------
        candidate : Candidate
            overflow label
        P : np.ndarray
            (n, 2) drawing points

        Returns
        -------
        blocked : np.ndarray
            per position
        '''
        out = np.zeros(len(P), dtype=bool)
        if not len(P):
            return out
        lines = shapely.linestrings(np.stack(attach_ends(candidate, P), axis=1))
        out[self.layout.body_tree.query(lines, predicate='intersects')[0]] = True
        out[self.layout.gap_tree.query(lines, predicate='intersects')[0]] = True
        return out

    def exits(self, candidate: Candidate, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        '''
        Where the straight binder (node to the attachment nearest to it) leaves
        the diagram at each position.

        Parameters
        ----------
        candidate : Candidate
            overflow label
        P : np.ndarray
            (n, 2) drawing points

        Returns
        -------
        gaps : np.ndarray
            index i of the boundary segment (ring[i] to ring[i + 1]) it crosses
            last, -1 - v if it starts at boundary node v and crosses nothing
            else, `INSIDE` for labels inside the diagram
        crossings : np.ndarray
            (n, 2) crossing points (NaN inside)
        ends : np.ndarray
            (n, 2) binder ends (NaN inside)
        '''
        n = len(P)
        gaps = np.full(n, INSIDE)
        crossings = np.full((n, 2), np.nan)
        ends = np.full((n, 2), np.nan)
        reg = self.region(candidate)
        if reg.ring is None or not n:
            return gaps, crossings, ends
        x0, y0, x1, y1 = candidate.shape.ink.bounds
        idx = np.flatnonzero(~shapely.contains_xy(reg.hull, P[:, 0] + (x0 + x1) / 2.0, P[:, 1] + (y0 + y1) / 2.0))
        if not len(idx):
            return gaps, crossings, ends
        node = np.asarray(candidate.node_pos, dtype=float)
        S, E = attach_ends(candidate, P[idx])
        lines = shapely.linestrings(np.stack([S, E], axis=1))
        coords, which = shapely.get_coordinates(shapely.intersection(lines, reg.ring_line), return_index=True)
        if not len(coords):
            return gaps, crossings, ends
        order = np.lexsort((np.hypot(*(coords - node).T), which))
        coords, which = coords[order], which[order]
        last = np.r_[which[1:] != which[:-1], True]
        k, C = which[last], coords[last]
        t = shapely.line_locate_point(reg.ring_line, shapely.points(C))
        seg = np.clip(np.searchsorted(reg.ring_t, t, side='right') - 1, 0, len(reg.ring) - 2)
        at_node = np.hypot(*(C - node).T) < GAP_EPS
        if at_node.any():
            v = int(np.argmin(np.hypot(*(reg.ring[:-1] - node).T)))
            seg = np.where(at_node, -1 - v, seg)
        gaps[idx[k]] = seg
        crossings[idx[k]] = C
        ends[idx[k]] = E[k]
        return gaps, crossings, ends

    def set_targets(self, placed: Dict[int, Candidate]):
        '''
        Gap targets (see `place_overflow`, step 3) from the labels at their first
        positions.

        Parameters
        ----------
        placed : Dict[int, Candidate]
            overflow labels at their first positions
        '''
        groups: Dict[Tuple[Hashable, int], List[Tuple[int, np.ndarray]]] = {}
        for lid, c in placed.items():
            g, _, _ = self.exits(c, np.asarray([c.position], dtype=float))
            if g[0] != INSIDE:
                key = (self.layout.obstacles.region(c.node_id), int(g[0]))
                groups.setdefault(key, []).append((lid, _centres(c, np.asarray([c.position], dtype=float))[0]))
        for (region, g), members in groups.items():
            n = len(members)
            reg = self.regions.get(region, self.regions[None])
            if g >= 0:
                a, b = reg.ring[g], reg.ring[g + 1]
                length = float(np.hypot(*(b - a)))
                members.sort(key=lambda m: float(np.dot(m[1] - a, b - a)))
                for lid, lo, hi in _zones(length, n, GAP_MARGIN_MM / MM_PER_UNIT, [m[0] for m in members]):
                    self.targets[lid] = (g, lo, hi)
            else:
                v = reg.ring[-1 - g]
                start, span = self._outside_angle(-1 - g, reg)
                members.sort(key=lambda m: (np.arctan2(*(m[1] - v)[::-1]) - start) % (2 * np.pi))
                for lid, lo, hi in _zones(span, n, np.radians(GAP_MARGIN_DEG), [m[0] for m in members]):
                    self.targets[lid] = (g, start + lo, start + hi)

    def _outside_angle(self, v: int, reg: Optional['_Region'] = None) -> Tuple[float, float]:
        '''
        Parameters
        ----------
        v : int
            boundary vertex index
        reg : Optional[_Region]
            outline (default: the whole diagram's)

        Returns
        -------
        start, span : Tuple[float, float]
            the angle range outside the diagram at the vertex, counterclockwise
        '''
        reg = reg or self.regions[None]
        m = len(reg.ring) - 1
        p = reg.ring[v]
        a_prev = np.arctan2(*(reg.ring[(v - 1) % m] - p)[::-1])
        a_next = np.arctan2(*(reg.ring[(v + 1) % m] - p)[::-1])
        span = (a_prev - a_next) % (2 * np.pi)
        mid = a_next + span / 2.0
        probe = p + GAP_PROBE * np.array([np.cos(mid), np.sin(mid)])
        if shapely.contains_xy(reg.hull, *probe):
            return a_prev, 2 * np.pi - span
        return a_next, span

    def gap_cost(self, candidate: Candidate, P: np.ndarray) -> np.ndarray:
        '''
        Parameters
        ----------
        candidate : Candidate
            overflow label
        P : np.ndarray
            (n, 2) drawing points

        Returns
        -------
        cost : np.ndarray
            `GAP_WEIGHT` · mm the label's centre lies outside its zone (measured
            along the gap), `GAP_TIER` outside its gap (0 for labels without a
            target)
        '''
        target = self.targets.get(candidate.label_id)
        if target is None or not len(P):
            return np.zeros(len(P))
        g, lo, hi = target
        reg = self.region(candidate)
        gaps, _, _ = self.exits(candidate, P)
        cost = np.full(len(P), GAP_TIER)
        same = gaps == g
        M = _centres(candidate, P[same])
        if g >= 0:
            a, b = reg.ring[g], reg.ring[g + 1]
            u = (b - a) / np.hypot(*(b - a))
            t = (M - a) @ u
            dev = np.maximum(lo - t, 0.0) + np.maximum(t - hi, 0.0)
        else:
            v = reg.ring[-1 - g]
            w = M - v
            ang = np.arctan2(w[:, 1], w[:, 0])
            off = np.minimum((lo - ang) % (2 * np.pi), (ang - hi) % (2 * np.pi))
            inside = ((ang - lo) % (2 * np.pi)) <= ((hi - lo) % (2 * np.pi)) + 1e-12
            dev = np.where(inside, 0.0, np.hypot(*w.T) * np.sin(np.minimum(off, np.pi / 2)))
        cost[same] = GAP_WEIGHT * dev * MM_PER_UNIT
        return cost

    def spots(self, candidate: Candidate, radius_mm: float, step_mm: float = FREE_STEP_MM) -> Tuple[np.ndarray, np.ndarray]:
        '''
        Parameters
        ----------
        candidate : Candidate
            overflow label (at its node)
        radius_mm : float
            search radius around the node
        step_mm : float
            grid step

        Returns
        -------
        positions : np.ndarray
            (n, 2) feasible drawing points
        keys : np.ndarray
            tier · `TIER` + cost per position
        '''
        memo = (candidate.label_id, candidate.shape, radius_mm, step_mm, self.aware, self.targets.get(candidate.label_id))
        if memo not in self._spots:
            P = self.positions(candidate, radius_mm, step_mm)
            key = self.keys(candidate, P)
            key.setflags(write=False)
            self._spots[memo] = P, key
        return self._spots[memo]

    def positions(self, candidate: Candidate, radius_mm: float, step_mm: float = FREE_STEP_MM) -> np.ndarray:
        '''
        `spots` without the keys.

        Parameters
        ----------
        candidate : Candidate
            overflow label (at its node)
        radius_mm : float
            search radius around the node
        step_mm : float
            grid step

        Returns
        -------
        positions : np.ndarray
            (n, 2) feasible drawing points
        '''
        memo = (candidate.label_id, candidate.shape, radius_mm, step_mm)
        if memo in self._positions:
            return self._positions[memo]
        step = step_mm / MM_PER_UNIT
        r = radius_mm / MM_PER_UNIT
        node = np.asarray(candidate.node_pos)
        xs = np.arange(-r, r + 1e-9, step)
        offsets = np.stack(np.meshgrid(xs, xs), axis=-1).reshape(-1, 2)
        P = node + offsets[np.hypot(*offsets.T) <= r]
        P = P[self.feasible(candidate, P)]
        P = P[self.dot_room(candidate, P)]
        P.setflags(write=False)
        self._positions[memo] = P
        return P

    def dot_room(self, candidate: Candidate, P: np.ndarray) -> np.ndarray:
        '''
        Whether the binder dot at the attachment nearest to the node keeps
        `DOT_CLEARANCE_MM` from edges, node markers and the letters of the labels
        at their nodes (the dot belongs to the label's footprint).

        Parameters
        ----------
        candidate : Candidate
            overflow label
        P : np.ndarray
            (n, 2) drawing points

        Returns
        -------
        ok : np.ndarray
            whether the dot has room at each position
        '''
        if not len(P):
            return np.ones(0, dtype=bool)
        ends = attach_ends(candidate, P)[1]
        clear = DOT_CLEARANCE_MM / MM_PER_UNIT
        discs = shapely.buffer(shapely.points(ends), DOT_RADIUS + clear)
        ok = np.ones(len(P), dtype=bool)
        ok[self.layout.obstacles.edge_tree.query(discs, predicate='intersects')[0]] = False
        ok[self.layout.ink_tree.query(discs, predicate='intersects')[0]] = False
        nodes = self.layout.obstacles.node_xy
        near = np.hypot(ends[:, None, 0] - nodes[None, :, 0], ends[:, None, 1] - nodes[None, :, 1]) < MARKER_RADIUS + DOT_RADIUS + clear
        ok &= ~near.any(axis=1)
        return ok

    def feasible(self, candidate: Candidate, P: np.ndarray, others: Optional[List[Candidate]] = None) -> np.ndarray:
        '''
        Parameters
        ----------
        candidate : Candidate
            overflow label
        P : np.ndarray
            (n, 2) drawing points
        others : Optional[List[Candidate]]
            placed overflow labels to keep the label distance to

        Returns
        -------
        ok : np.ndarray
            whether the label fits at each position
        '''
        shape = candidate.shape
        ok = np.ones(len(P), dtype=bool)
        if not len(P):
            return ok
        clear = clearance_shape(shape, shape.padding * OVERFLOW_EDGE_CLEARANCE_MM / PADDING_MM)
        # each edge moved to the label instead of the label to each position; a few edges per position first, they rule
        # most of the bad ones out
        i, j = self.layout.obstacles.edge_tree.query(_boxes(clear, P))
        if len(i):
            shapely.prepare(clear)
            few = np.arange(len(i)) - np.searchsorted(i, i) < FEW_EDGES
            for part in (few, ~few):
                part = part & ok[i]
                ok[i[part][shapely.intersects(clear, shapely.linestrings(self.edge_xy[j[part]] - P[i[part], None]))]] = False
        circles = self.layout.obstacles.circle_tree
        if circles is not None:
            idx = np.flatnonzero(ok)
            hits = circles.query(translate_many(shape.pad, P[idx]), predicate='dwithin', distance=CIRCLE_HALF_WIDTH)
            ok[idx[hits[0]]] = False
        idx = np.flatnonzero(ok)
        if len(idx) and self.spacers:
            i, j = self.spacer_tree.query(_boxes(shape.spacer, P[idx]))
            if len(i):
                near, at = np.unique(i, return_inverse=True)
                hit = shapely.intersects(self.spacer_tree.geometries[j], translate_many(shape.spacer, P[idx[near]])[at])
                ok[idx[i[hit]]] = False
        if self.nesting is not None:
            idx = np.flatnonzero(ok)
            ok[idx[self.in_foreign_disc(candidate, P[idx])]] = False
        idx = np.flatnonzero(ok)
        if len(idx):
            nodes = self.layout.obstacles.node_xy
            if self.nesting is None:
                own = np.hypot(*(nodes - np.asarray(candidate.node_pos)).T) <= 1e-9
            else:
                own = np.array([n == candidate.node_id for n in self.layout.obstacles.node_ids], dtype=bool)
            for mask, keep in ((own, self.keep), (~own, FOREIGN_NODE_MM / MM_PER_UNIT)):
                if not mask.any() or not len(idx):
                    continue
                rel = nodes[None, mask] - P[idx, None]
                x0, y0, x1, y1 = shape.ink.bounds
                i, j = np.nonzero((rel[..., 0] >= x0 - keep) & (rel[..., 0] <= x1 + keep) &
                                  (rel[..., 1] >= y0 - keep) & (rel[..., 1] <= y1 + keep))
                for letter in _node_keep(shape, keep) if len(i) else ():
                    ok[idx[i[shapely.intersects_xy(letter, rel[i, j, 0], rel[i, j, 1])]]] = False
                idx = np.flatnonzero(ok)
        idx = np.flatnonzero(ok)
        if len(idx) and others:
            B = _bounds(shape.spacer, P[idx])
            for other in others:
                x0, y0, x1, y1 = _bounds(other.shape.spacer, np.asarray([other.position]))[0]
                near = idx[(B[:, 0] <= x1) & (B[:, 2] >= x0) & (B[:, 1] <= y1) & (B[:, 3] >= y0)]
                near = near[ok[near]]
                if len(near):
                    spacer = shapely.affinity.translate(other.shape.spacer, *other.position)
                    ok[near[shapely.intersects(translate_many(shape.spacer, P[near]), spacer)]] = False
        return ok

    def keys(self, candidate: Candidate, P: np.ndarray, others: Optional[List[Candidate]] = None) -> np.ndarray:
        '''
        Quality of positions (Q9.0): tier · `TIER` + cost, see `place_overflow`.

        Parameters
        ----------
        candidate : Candidate
            overflow label
        P : np.ndarray
            (n, 2) drawing points
        others : Optional[List[Candidate]]
            placed overflow labels, counted for the balance

        Returns
        -------
        keys : np.ndarray
            key per position (smaller is better)
        '''
        return self._keys(candidate, P, others, False)

    def best_first(self, candidate: Candidate, P: np.ndarray, others: Optional[List[Candidate]] = None) -> Iterator[np.ndarray]:
        '''
        The positions in the order of their `keys` (ties: as in `P`), computing the
        expensive part of a key (balance, binder room) only for positions that can be next:
        without that part a key is a lower bound.

        Parameters
        ----------
        candidate : Candidate
            overflow label
        P : np.ndarray
            (n, 2) drawing points
        others : Optional[List[Candidate]]
            placed overflow labels, counted for the balance

        Yields
        ------
        position : np.ndarray
            next best position
        '''
        if self.cfg.w_overflow_balance < 0:
            yield from P[np.argsort(self.keys(candidate, P, others), kind='stable')]
            return
        bound = self._keys(candidate, P, others, True) - KEY_EPS
        order = np.argsort(bound, kind='stable')
        waiting: List[Tuple[float, int]] = []
        done, size = 0, BOUND_CHUNK
        while done < len(order) or waiting:
            idx = order[done:done + size]
            if len(idx):
                for k, i in zip(self.keys(candidate, P[idx], others), idx):
                    heapq.heappush(waiting, (float(k), int(i)))
                done, size = done + len(idx), 2 * size
            limit = bound[order[done]] if done < len(order) else np.inf
            while waiting and waiting[0][0] < limit:
                yield P[heapq.heappop(waiting)[1]]

    def _keys(self, candidate: Candidate, P: np.ndarray, others: Optional[List[Candidate]], bound: bool) -> np.ndarray:
        '''
        `keys`, or with `bound` the keys without balance and binder room (both >= 0).
        '''
        if not len(P):
            return np.empty(0)
        shape = candidate.shape
        node = np.asarray(candidate.node_pos)
        x0, y0, x1, y1 = shape.ink.bounds
        tier = np.zeros(len(P))
        off = self.marker if self.cfg.marker_half_plane != 'off' else 0.0
        if candidate.disc > 0:
            # a disc (T7): above its top / below its bottom
            off = candidate.disc
        if candidate.label_type == LabelType.INTENT:
            tier = (P[:, 1] + y0 < node[1] + off - 1e-9).astype(float)
        elif candidate.label_type == LabelType.EXTENT:
            tier = (P[:, 1] + y1 > node[1] - off + 1e-9).astype(float)
        close = shapely.distance(shape.ink, shapely.points(node - P)) * MM_PER_UNIT
        if candidate.disc > 0:
            close = np.maximum(close - candidate.disc * MM_PER_UNIT, 0.0)
        cost = close
        if not bound:
            segs = np.concatenate([self.segs] + [_hull_segments(o) for o in others or []])
            nodes = self._other_nodes(candidate)
            origins, dirs, sides = _balance_rays(x0, y0, x1, y1)
            balance = np.empty(len(P))
            for idx in _tiles(P):
                free = _ray(P[idx, None, :] + origins[None], dirs, segs, nodes, self.marker)
                crowd = BALANCE_CAP_MM - np.stack([free[:, sides == k].min(axis=1) for k in range(4)], axis=1) * MM_PER_UNIT
                balance[idx] = (np.clip(crowd, 0.0, None) ** 2).sum(axis=1) / BALANCE_CAP_MM
            room = self.room(candidate, P, others)
            cost = close + self.cfg.w_overflow_balance * balance + W_BINDER_ROOM * (BINDER_ROOM_MM - room) ** 2 / BINDER_ROOM_MM
        if self.aware:
            cost = cost + BLOCKED_MM * self.blocked(candidate, P)
        hull = self.region(candidate).hull
        if hull is not None:
            inside = shapely.contains_xy(hull, P[:, 0] + (x0 + x1) / 2.0, P[:, 1] + (y0 + y1) / 2.0)
            cost = cost + inside * self.cfg.overflow_inside_mm
        if self.nesting is not None:
            # inner labels inside their own disc first, but the half plane before that (T7)
            tier = tier + DISC_TIER * self.outside_disc(candidate, P)
        return tier * TIER + cost + self.gap_cost(candidate, P)

    def _other_nodes(self, candidate: Candidate) -> np.ndarray:
        '''
        Parameters
        ----------
        candidate : Candidate
            label

        Returns
        -------
        nodes : np.ndarray
            (n, 2) node markers other than the label's own (for an outer node of a
            nested diagram also not those of its inner diagram)
        '''
        nodes = self.layout.obstacles.node_xy
        keep = np.hypot(*(nodes - np.asarray(candidate.node_pos)).T) > 1e-9
        if candidate.disc > 0:
            keep &= np.array([self.layout.obstacles.region(n) != candidate.node_id
                              for n in self.layout.obstacles.node_ids], dtype=bool)
        return nodes[keep]

    def refine(self, candidate: Candidate, others: List[Candidate], radius_mm: float, step_mm: float) -> Tuple[float, float]:
        '''
        Best position on a `step_mm` grid within `radius_mm` of the current one:
        feasible, label distance to the other overflow labels, dot room; the other
        overflow labels count for the balance.

        Parameters
        ----------
        candidate : Candidate
            overflow label at its current position
        others : List[Candidate]
            the other overflow labels at their current positions
        radius_mm : float
            search radius
        step_mm : float
            grid step

        Returns
        -------
        position : Tuple[float, float]
            refined drawing point
        '''
        r = radius_mm / MM_PER_UNIT
        others = self._in_reach(candidate, others, r)
        memo = (candidate.label_id, candidate.shape, candidate.position, radius_mm, step_mm, self.aware,
                self.targets.get(candidate.label_id), tuple((o.label_id, o.shape, o.position) for o in others))
        if memo not in self._refined:
            self._refined[memo] = self._refine(candidate, others, r, step_mm)
        return self._refined[memo]

    def _in_reach(self, candidate: Candidate, others: List[Candidate], r: float) -> List[Candidate]:
        '''
        Parameters
        ----------
        candidate : Candidate
            overflow label at its current position
        others : List[Candidate]
            other overflow labels
        r : float
            how far the label may move (normalized units)

        Returns
        -------
        near : List[Candidate]
            those that can matter for a position within `r`: no farther from the letters or the straight
            binder than the balance rays (the farthest anything in `feasible` / `keys` looks)
        '''
        (x, y), (nx, ny) = candidate.position, candidate.node_pos
        ink = candidate.shape.ink.bounds
        rays = _balance_rays(*ink)[1]
        grow = r + BALANCE_CAP_MM / MM_PER_UNIT * max(1.0, float(np.hypot(*rays.T).max())) + 1e-6
        ring = candidate.shape.dot_ring.bounds
        x0, y0 = min(ring[0] + x, nx) - grow, min(ring[1] + y, ny) - grow
        x1, y1 = max(ring[2] + x, nx) + grow, max(ring[3] + y, ny) + grow
        near = []
        for o in others:
            a0, b0, a1, b1 = o.shape.spacer.bounds
            u, v = o.position
            if a0 + u <= x1 and a1 + u >= x0 and b0 + v <= y1 and b1 + v >= y0:
                near.append(o)
        return near

    def _refine(self, candidate: Candidate, others: List[Candidate], r: float, step_mm: float) -> Tuple[float, float]:
        '''
        `refine` with the overflow labels in reach only, not cached.
        '''
        p = np.asarray(candidate.position)
        xs = np.arange(-r, r + 1e-9, step_mm / MM_PER_UNIT)
        P = p + np.stack(np.meshgrid(xs, xs), axis=-1).reshape(-1, 2)
        P = P[self.feasible(candidate, P, others)]
        P = P[self.dot_room(candidate, P)]
        if not len(P):
            return float(p[0]), float(p[1])
        current = self.keys(candidate, p[None], others)[0]
        if self.cfg.w_overflow_balance >= 0:
            # only positions that can beat the current one
            P = P[self._keys(candidate, P, others, True) - KEY_EPS < current]
            if not len(P):
                return float(p[0]), float(p[1])
        keys = self.keys(candidate, P, others)
        i = int(np.argmin(keys))
        if keys[i] >= current:
            return float(p[0]), float(p[1])
        return float(P[i, 0]), float(P[i, 1])

def _tiles(P: np.ndarray) -> List[np.ndarray]:
    '''
    Parameters
    ----------
    P : np.ndarray
        (n, 2) positions

    Returns
    -------
    tiles : List[np.ndarray]
        indices of positions that lie together (squares of `RAY_TILE_MM`, at most `RAY_CHUNK` each), so
        the rays of a group only have to look at the obstacles around it
    '''
    cells = np.floor(P / (RAY_TILE_MM / MM_PER_UNIT)).astype(int)
    order = np.lexsort(cells.T)
    cuts = np.flatnonzero((np.diff(cells[order], axis=0) != 0).any(axis=1)) + 1
    return [part[s:s + RAY_CHUNK] for part in np.split(order, cuts) for s in range(0, len(part), RAY_CHUNK)]

def _centres(candidate: Candidate, P: np.ndarray) -> np.ndarray:
    '''
    Parameters
    ----------
    candidate : Candidate
        label
    P : np.ndarray
        (n, 2) drawing points

    Returns
    -------
    centres : np.ndarray
        (n, 2) centres of the letters' bounding box at the drawing points
    '''
    x0, y0, x1, y1 = candidate.shape.ink.bounds
    return P + np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])

def _zones(length: float, n: int, margin: float, lids: List[int]) -> List[Tuple[int, float, float]]:
    '''
    Free zones of the n labels of one gap along it (a boundary segment, or the
    outside angle at a boundary node): targets at i / (n + 1) of the length; label
    i owns the slot between the midpoints to its neighbours' targets (the ends for
    the first and last) and may cross anywhere in it at least `margin` from the
    slot borders. A slot shorter than 2 · margin shrinks to its target.

    Parameters
    ----------
    length : float
        length of the gap (units or radians)
    n : int
        number of labels in it
    margin : float
        distance a crossing keeps from its slot borders
    lids : List[int]
        label ids in their order along the gap

    Returns
    -------
    zones : List[Tuple[int, float, float]]
        (label id, start, end) per label, measured along the gap
    '''
    z = [(i + 1) / (n + 1) * length for i in range(n)]
    borders = [0.0] + [(z[i] + z[i + 1]) / 2.0 for i in range(n - 1)] + [length]
    return [(lid, min(borders[i] + margin, z[i]), max(borders[i + 1] - margin, z[i])) for i, lid in enumerate(lids)]

def _hull_segments(candidate: Candidate) -> np.ndarray:
    '''
    Parameters
    ----------
    candidate : Candidate
        placed label

    Returns
    -------
    segments : np.ndarray
        (m, 2, 2) edges of the convex hull of its letters (balance obstacles)
    '''
    ring = np.asarray(candidate.ink.convex_hull.exterior.coords)
    return np.stack([ring[:-1], ring[1:]], axis=1)

def _balance_rays(x0: float, y0: float, x1: float, y1: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''
    Rays that measure the free space on the four sides of a label (letter bounds
    x0..x1, y0..y1): per side, straight rays from both ends and the middle of the
    side, and diagonal rays from its two corners (so a neighbour beyond a corner
    counts too).

    Returns
    -------
    origins : np.ndarray
        (k, 2) ray origins relative to the drawing point
    directions : np.ndarray
        (k, 2) unit directions
    sides : np.ndarray
        (k,) side of each ray: 0 left, 1 right, 2 down, 3 up
    '''
    d = 1.0 / np.sqrt(2.0)
    origins, dirs, sides = [], [], []
    for f in BALANCE_FRACTIONS:
        y = y0 + f * (y1 - y0)
        x = x0 + f * (x1 - x0)
        origins += [(x0, y), (x1, y), (x, y0), (x, y1)]
        dirs += [(-1, 0), (1, 0), (0, -1), (0, 1)]
        sides += [0, 1, 2, 3]
    for (cx, cy), (dx, dy), (sx, sy) in [((x0, y0), (-d, -d), (0, 2)), ((x1, y0), (d, -d), (1, 2)),
                                         ((x0, y1), (-d, d), (0, 3)), ((x1, y1), (d, d), (1, 3))]:
        origins += [(cx, cy), (cx, cy)]
        dirs += [(dx, dy), (dx, dy)]
        sides += [sx, sy]
    return np.array(origins, dtype=float), np.array(dirs, dtype=float), np.array(sides)

def _ray(O: np.ndarray, D: np.ndarray, segs: np.ndarray, nodes: np.ndarray, marker: float) -> np.ndarray:
    '''
    Free distance along rays to the nearest segment or node marker, capped at
    `BALANCE_CAP_MM`.

    Parameters
    ----------
    O : np.ndarray
        (n, k, 2) ray origins
    D : np.ndarray
        (k, 2) unit directions
    segs : np.ndarray
        (m, 2, 2) obstacle segments
    nodes : np.ndarray
        (j, 2) node marker centres
    marker : float
        node marker radius

    Returns
    -------
    free : np.ndarray
        (n, k) distances
    '''
    cap = BALANCE_CAP_MM / MM_PER_UNIT
    free = np.full(O.shape[:2], cap)
    # only obstacles within reach of the origins can be hit before the cap (exact)
    reach = cap * float(np.hypot(*D.T).max()) if len(D) else 0.0
    lo, hi = O.reshape(-1, 2).min(axis=0) - reach, O.reshape(-1, 2).max(axis=0) + reach
    if len(segs):
        near = (np.minimum(segs[:, 0], segs[:, 1]) <= hi).all(axis=1) & (np.maximum(segs[:, 0], segs[:, 1]) >= lo).all(axis=1)
        segs = segs[near]
    if len(nodes):
        nodes = nodes[((nodes >= lo - marker) & (nodes <= hi + marker)).all(axis=1)]
    if len(segs):
        A = segs[:, 0]
        E = segs[:, 1] - A
        denom = D[:, None, 0] * E[None, :, 1] - D[:, None, 1] * E[None, :, 0]
        AO = A[None, None] - O[:, :, None]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (AO[..., 0] * E[None, None, :, 1] - AO[..., 1] * E[None, None, :, 0]) / denom[None]
            u = (AO[..., 0] * D[None, :, None, 1] - AO[..., 1] * D[None, :, None, 0]) / denom[None]
        hit = (np.abs(denom[None]) > 1e-12) & (t >= 0) & (u >= 0) & (u <= 1)
        free = np.minimum(free, np.where(hit, t, np.inf).min(axis=-1))
    if len(nodes):
        OC = O[:, :, None] - nodes[None, None]
        b = (OC * D[None, :, None]).sum(axis=-1)
        c = (OC ** 2).sum(axis=-1) - marker ** 2
        disc = b ** 2 - c
        t = -b - np.sqrt(np.clip(disc, 0.0, None))
        hit = (disc >= 0) & (t >= -marker)
        free = np.minimum(free, np.where(hit, np.clip(t, 0.0, None), np.inf).min(axis=-1))
    return free

def _choose(overflow: Dict[int, Candidate], spots: Dict[int, Tuple[np.ndarray, np.ndarray]], aware: bool = False) -> Dict[int, int]:
    '''
    Choose one position per label. Every label points at its best position left;
    if two of these collide (spacers overlap; with `aware` also: their straight
    binders cross, or one runs through the other label's body), the label that would lose most by
    taking its best position compatible with the others keeps its choice, and the
    positions of other labels colliding with it are removed. Repeated until the
    choices are compatible. Only the `TOP_SPOTS` best positions per label take part.

    Parameters
    ----------
    overflow : Dict[int, Candidate]
        overflow labels
    spots : Dict[int, Tuple[np.ndarray, np.ndarray]]
        positions and keys per label
    aware : bool
        whether straight binders count for collisions

    Returns
    -------
    chosen : Dict[int, int]
        index of the chosen position per label (labels without position are missing)
    '''
    lids = [lid for lid in sorted(spots) if len(spots[lid][0])]
    if not lids:
        return {}
    top = {lid: np.argsort(spots[lid][1], kind='stable')[:TOP_SPOTS] for lid in lids}
    per_label = [translate_many(overflow[lid].shape.spacer, spots[lid][0][top[lid]]) for lid in lids]
    spacers = np.concatenate(per_label)
    owner = np.concatenate([np.full(len(top[lid]), i) for i, lid in enumerate(lids)])
    start = np.concatenate([[0], np.cumsum([len(top[lid]) for lid in lids])])
    keys = np.concatenate([spots[lid][1][top[lid]] for lid in lids])
    lines, bodies = [], []
    for lid in lids if aware else []:
        c, P = overflow[lid], spots[lid][0][top[lid]]
        E = attach_ends(c, P)[1]
        lines.append(shapely.linestrings(np.stack([np.broadcast_to(np.asarray(c.node_pos, dtype=float), E.shape), E], axis=1)))
        bodies.append(translate_many(c.shape.body, P))
    spacer_tree = STRtree(spacers)
    if aware:
        lines, bodies = np.concatenate(lines), np.concatenate(bodies)
        line_tree, body_tree = STRtree(lines), STRtree(bodies)
    known: Dict[int, np.ndarray] = {}

    def nbrs(g: int) -> np.ndarray:
        # positions of other labels that collide with position g: only computed for positions some label points at,
        # a small part of all pairs
        if g not in known:
            hits = [spacer_tree.query(spacers[g], predicate='intersects')]
            if aware:
                hits += [line_tree.query(lines[g], predicate='crosses'), body_tree.query(lines[g], predicate='intersects'),
                         line_tree.query(bodies[g], predicate='intersects')]
            hits = np.concatenate(hits)
            known[g] = hits[owner[hits] != owner[g]]
        return known[g]

    alive = np.ones(len(keys), dtype=bool)
    fixed: Dict[int, int] = {}

    def best(i: int, banned: np.ndarray = None) -> Optional[int]:
        idx = np.arange(start[i], start[i + 1])
        mask = alive[idx]
        if banned is not None:
            mask &= ~np.isin(idx, banned)
        if not mask.any():
            return None
        return int(idx[mask][np.argmin(keys[idx][mask])])

    while True:
        open_ = [i for i in range(len(lids)) if i not in fixed]
        picks = {i: best(i) for i in open_}
        picks = {i: g for i, g in picks.items() if g is not None}
        if not picks:
            break
        pick_set = set(picks.values())
        partners = {i: [owner[h] for h in nbrs(g) if h in pick_set] for i, g in picks.items()}
        clashing = [i for i in picks if partners[i]]
        if not clashing:
            fixed.update(picks)
            break
        loss = {}
        for i in clashing:
            banned = np.concatenate([nbrs(picks[j]) for j in partners[i]])
            alt = best(i, banned)
            loss[i] = np.inf if alt is None else keys[alt] - keys[picks[i]]
        i = max(clashing, key=lambda j: (loss[j], -keys[picks[j]]))
        fixed[i] = picks[i]
        alive[np.arange(start[i], start[i + 1])] = False
        alive[nbrs(picks[i])] = False
    return {lids[i]: int(top[lids[i]][g - start[i]]) for i, g in fixed.items()}

def _fallback(
        layout: Layout,
        lid: int,
        candidate: Candidate,
        result: Dict[int, Candidate],
        context: '_Context',
        cfg: Config
) -> Optional[Candidate]:
    '''
    Place a label that got no position in `_place` among the placed overflow
    labels (T12.4). For each scale of `FALLBACK_SCALES`, the positions within
    scale · `cfg.overflow_radius_mm` on a scale · `FREE_STEP_MM` grid that keep
    the rules of step 1 and the label distance to the placed overflow labels,
    and whose letters (body) stay off their binders, are tried best key first:
    at most `FALLBACK_TRIES` positions, each at least `FALLBACK_SPREAD` grid
    steps from the ones tried before; the first with an acceptable binder (soft
    rules, no binder crossings) is taken.

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id
    candidate : Candidate
        overflow label (at its node, no binder)
    result : Dict[int, Candidate]
        overflow labels; those with a binder are placed
    context : _Context
        free-space context
    cfg : Config
        configuration

    Returns
    -------
    candidate : Optional[Candidate]
        label with position and binder, None if nothing fits
    '''
    placed = [c for o, c in result.items() if o != lid and c.binder is not None]
    lines = [c.binder.line for c in placed]
    for scale in FALLBACK_SCALES:
        P = context.positions(candidate, scale * cfg.overflow_radius_mm, scale * FREE_STEP_MM)
        P = P[context.feasible(candidate, P, placed)]
        if len(P) and lines:
            hits = STRtree(lines).query(translate_many(candidate.shape.body, P), predicate='intersects')
            P = np.delete(P, np.unique(hits[0]), axis=0)
        if not len(P):
            continue
        for p in _spread(context.best_first(candidate, P, placed), FALLBACK_SPREAD * scale * FREE_STEP_MM / MM_PER_UNIT, FALLBACK_TRIES):
            c = candidate.moved(p)
            r = route(layout, lid, c, result, cfg, soft=True, attachment_slack=ATTACH_SLACK_MM / MM_PER_UNIT,
                      allow_binder_crossings=False)
            if r is not None:
                return c.moved(c.position, r[0])
    return None

def _fallback_rows(
        layout: Layout,
        lid: int,
        rows: List[Candidate],
        result: Dict[int, Candidate],
        context: '_Context',
        cfg: Config
) -> Optional[Candidate]:
    '''
    `_fallback` for each row layout of a label (T12.3): the one with the least
    `_row_cost` (binder length, `ROW_VARIANT_MM` more for a variant).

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
        free-space context
    cfg : Config
        configuration

    Returns
    -------
    candidate : Optional[Candidate]
        label with position and binder, None if no layout fits
    '''
    best: Optional[Tuple[float, Candidate]] = None
    for i, candidate in enumerate(rows):
        found = _fallback(layout, lid, candidate, result, context, cfg)
        if found is not None and (best is None or _row_cost(found, i > 0) < best[0]):
            best = (_row_cost(found, i > 0), found)
    return None if best is None else best[1]

def _row_cost(candidate: Candidate, variant: bool) -> float:
    '''
    Parameters
    ----------
    candidate : Candidate
        placed overflow label
    variant : bool
        whether it is set in a row variant

    Returns
    -------
    cost : float
        binder length, plus `ROW_VARIANT_MM` for a variant (units)
    '''
    return candidate.binder.length + (ROW_VARIANT_MM / MM_PER_UNIT if variant else 0.0)

def _spread(P: Iterable[np.ndarray], spread: float, limit: int) -> Iterator[np.ndarray]:
    '''
    The first positions of `P` (in order) that lie at least `spread` from every
    position yielded before, at most `limit` of them.

    Parameters
    ----------
    P : np.ndarray
        (n, 2) positions, best first
    spread : float
        least distance between yielded positions
    limit : int
        most positions

    Returns
    -------
    positions : Iterator[np.ndarray]
        the chosen positions, lazily
    '''
    taken: List[np.ndarray] = []
    for p in P:
        if len(taken) >= limit:
            return
        if any(np.hypot(*(p - q)) < spread for q in taken):
            continue
        taken.append(p)
        yield p

def _acceptable(c: Conflicts) -> bool:
    '''
    Parameters
    ----------
    c : Conflicts
        conflicts of a binder

    Returns
    -------
    acceptable : bool
        whether the fallback accepts the binder (soft rules, no binder crossings)
    '''
    return c.acceptable(True) and not c.binder_cross

def _blockers(
        layout: Layout,
        lid: int,
        candidate: Candidate,
        result: Dict[int, Candidate],
        context: '_Context',
        cfg: Config
) -> List[int]:
    '''
    Placed overflow labels that keep a label from its fallback spots, most
    blocking first. The spots are those `_fallback` would look at if no overflow
    label were placed (per scale of `FALLBACK_SCALES` the `FALLBACK_TRIES` best
    keys, `FALLBACK_SPREAD` grid steps apart) that then get an acceptable binder.
    A placed overflow label blocks such a spot if the label distance to it is
    not kept or that binder is not acceptable with it alone (letters, binder or
    dot in the way). Ranked by the spots it blocks alone, then by all spots it
    blocks.

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id
    candidate : Candidate
        overflow label (at its node, no binder)
    result : Dict[int, Candidate]
        overflow labels; those with a binder are placed
    context : _Context
        free-space context
    cfg : Config
        configuration

    Returns
    -------
    blockers : List[int]
        label ids of the blocking overflow labels, most blocking first
    '''
    placed = {o: c for o, c in result.items() if o != lid and c.binder is not None}
    if not placed:
        return []
    spacers = {o: shapely.affinity.translate(c.shape.spacer, *c.position) for o, c in placed.items()}
    alone, total = Counter(), Counter()
    for scale in FALLBACK_SCALES:
        P = context.positions(candidate, scale * cfg.overflow_radius_mm, scale * FREE_STEP_MM)
        P = P[context.feasible(candidate, P)]
        if not len(P):
            continue
        for p in _spread(context.best_first(candidate, P), FALLBACK_SPREAD * scale * FREE_STEP_MM / MM_PER_UNIT, FALLBACK_TRIES):
            c = candidate.moved(p)
            r = route(layout, lid, c, {}, cfg, soft=True, attachment_slack=ATTACH_SLACK_MM / MM_PER_UNIT,
                      allow_binder_crossings=False)
            if r is None:
                continue
            spacer = shapely.affinity.translate(c.shape.spacer, *p)
            who = [o for o, other in placed.items()
                   if spacer.intersects(spacers[o]) or not _acceptable(conflicts(layout, lid, c, r[0], {o: other}, soft=True))]
            total.update(who)
            if len(who) == 1:
                alone[who[0]] += 1
    return sorted(total, key=lambda o: (-alone[o], -total[o], o))

def _move_blocker(
        layout: Layout,
        lid: int,
        overflow: Dict[int, Candidate],
        result: Dict[int, Candidate],
        context: '_Context',
        cfg: Config,
        rows: Optional[List[Candidate]] = None
) -> Optional[Dict[int, Candidate]]:
    '''
    Fallback for a label that `_fallback` cannot place: one of the
    `cfg.fallback_moves` most blocking overflow labels (`_blockers`) is taken
    away, the label is placed with `_fallback_rows`, then the blocker is placed
    again with `_fallback` around it (in the row layout it has). Of the
    blockers for which both find a place, the one whose move adds the least
    binder length (the label's `_row_cost` plus the blocker's new binder minus
    its old one) is moved.

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id
    overflow : Dict[int, Candidate]
        overflow labels at their nodes (no binder)
    result : Dict[int, Candidate]
        overflow labels; those with a binder are placed
    context : _Context
        free-space context
    cfg : Config
        configuration
    rows : Optional[List[Candidate]]
        the label's row layouts (`_fallback_rows`), None: its own only

    Returns
    -------
    result : Optional[Dict[int, Candidate]]
        new overflow labels (the label placed, the blocker moved), None if no move works
    '''
    rows = rows or [overflow[lid]]
    best: Optional[Tuple[float, Dict[int, Candidate]]] = None
    for other in _blockers(layout, lid, overflow[lid], result, context, cfg)[:cfg.fallback_moves]:
        trial = dict(result)
        home = result[other].moved(overflow[other].position)
        trial[other] = home
        found = _fallback_rows(layout, lid, rows, trial, context, cfg)
        if found is None:
            continue
        trial[lid] = found
        moved = _fallback(layout, other, home, trial, context, cfg)
        if moved is None:
            continue
        trial[other] = moved
        added = _row_cost(found, found.text != rows[0].text) + moved.binder.length - result[other].binder.length
        if best is None or added < best[0]:
            best = (added, trial)
    return None if best is None else best[1]

def _tight(
        layout: Layout,
        lid: int,
        rows: List[Candidate],
        current: Candidate,
        rest: Dict[int, Candidate],
        context: _Context,
        cfg: Config
) -> Optional[Candidate]:
    '''
    Last try for a label without an acceptable binder (T16). The binder from step 5
    stays if all it does is pass another node closely, without running over its
    marker (`MARKER_RADIUS`): better than a label farther away. Otherwise binders
    may pass other nodes at `NODE_TIGHT_MM` instead of `NODE_RADIUS`, which opens the
    way between nodes that are close together: the result of `place_routed` (ranks
    positions by the binder they really need, so it stays closer), else of
    `_fallback_rows`.

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id
    rows : List[Candidate]
        the label's row layouts (`_fallback_rows`)
    current : Candidate
        the label as step 5 left it (binder None: no position)
    rest : Dict[int, Candidate]
        overflow labels, this one at its node; those with a binder are placed
    context : _Context
        free-space context
    cfg : Config
        configuration

    Returns
    -------
    candidate : Optional[Candidate]
        label with position and binder, None if nothing fits
    '''
    radius, layout.node_radius = layout.node_radius, MARKER_RADIUS
    try:
        if current.binder is not None and _acceptable(conflicts(layout, lid, current, current.binder, rest, soft=True)):
            return current
        layout.node_radius = NODE_TIGHT_MM / MM_PER_UNIT
        found = place_routed(layout, lid, rows, rest, context, cfg, _row_cost) if cfg.routed_binders else None
        return found if found is not None else _fallback_rows(layout, lid, rows, rest, context, cfg)
    finally:
        layout.node_radius = radius

def _with_binder(
        layout: Layout,
        lid: int,
        candidate: Candidate,
        spots: Tuple[np.ndarray, np.ndarray],
        result: Dict[int, Candidate],
        placed: Dict[int, Candidate],
        context: _Context,
        cfg: Config
) -> Tuple[Candidate, bool]:
    '''
    Binder for a placed overflow label: straight if conflict-free (the dot may
    slide along its ring to points at most `ATTACH_SLACK_MM` farther), else a
    curve (soft rules, no binder crossings). If no binder is acceptable, the
    next best positions are tried (Q9.5); if none works, the first position keeps
    the binder with the fewest conflicts.

    Parameters
    ----------
    layout : Layout
        fixed context
    lid : int
        label id
    candidate : Candidate
        label at its chosen position
    spots : Tuple[np.ndarray, np.ndarray]
        positions and keys of the label
    result : Dict[int, Candidate]
        overflow labels; those with a binder are placed
    placed : Dict[int, Candidate]
        chosen positions of all overflow labels
    context : _Context
        free-space context
    cfg : Config
        configuration

    Returns
    -------
    candidate : Candidate
        label with position and binder
    acceptable : bool
        False if the binder is the one with the fewest conflicts of an unacceptable set
    '''
    r = route(layout, lid, candidate, result, cfg, soft=True, attachment_slack=ATTACH_SLACK_MM / MM_PER_UNIT, allow_binder_crossings=False)
    if r is not None:
        return candidate.moved(candidate.position, r[0]), True
    P, keys = spots
    others = [c for o, c in placed.items() if o != lid]
    order = np.argsort(keys, kind='stable')
    ok = context.feasible(candidate, P[order], others)
    for p in P[order][ok][:MAX_POSITION_TRIES]:
        c = candidate.moved(p)
        r = route(layout, lid, c, result, cfg, soft=True, attachment_slack=ATTACH_SLACK_MM / MM_PER_UNIT, allow_binder_crossings=False)
        if r is not None:
            placed[lid] = c
            return c.moved(c.position, r[0]), True
    r = route(layout, lid, candidate, result, cfg, soft=True, attachment_slack=ATTACH_SLACK_MM / MM_PER_UNIT, any_binder=True, allow_binder_crossings=False)
    return candidate.moved(candidate.position, r[0]), False

@lru_cache(maxsize=None)
def _node_keep(shape: LabelShape, keep: float) -> Tuple[BaseGeometry, ...]:
    '''
    Letters grown by the node marker radius + node gap (cached per shape): no node
    centre may lie inside.

    Parameters
    ----------
    shape : LabelShape
        label shape
    keep : float
        distance

    Returns
    -------
    grown : Tuple[BaseGeometry, ...]
        prepared grown letters, one by one (merging them is expensive and not needed)
    '''
    grown = shapely.buffer(shapely.get_parts(shape.ink), keep)
    shapely.prepare(grown)
    return tuple(grown)

def _bounds(geom: BaseGeometry, P: np.ndarray) -> np.ndarray:
    '''
    Bounding boxes (n, 4) of a geometry moved to each position.
    '''
    x0, y0, x1, y1 = geom.bounds
    return np.column_stack([P[:, 0] + x0, P[:, 1] + y0, P[:, 0] + x1, P[:, 1] + y1])

def _boxes(geom: BaseGeometry, P: np.ndarray) -> np.ndarray:
    '''
    `_bounds` as polygons, slightly larger so that rounding never loses a neighbour.
    '''
    return shapely.box(*(_bounds(geom, P) + np.array([-1e-9, -1e-9, 1e-9, 1e-9])).T)
