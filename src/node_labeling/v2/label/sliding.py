import numpy as np
import networkx as nx
import shapely

from dataclasses import dataclass
from typing import Callable, Dict, Hashable, Iterable, List, Optional, Tuple

from shapely.geometry import LineString
from shapely.strtree import STRtree

from node_labeling.label.formatter import format_label_text
from node_labeling.models.label_type import LabelType
from node_labeling.utils.config import Config
from node_labeling.utils.graph_lattice import GraphLattice
from node_labeling.utils.constants import (
    EDGE_CLEARANCE_MM, LINE_WIDTH, MM_PER_UNIT, NODE_GAP_MM, NODE_SIZE, PADDING_MM, PLACEMENT_STEP_MM,
    SHAPE_TOLERANCE_MM, SLIDER_STEP_MM, SLIDER_TOL_MM, V2_ROW_BREAK
)
from node_labeling.v2.filter.shape_rules import LabelRules, Obstacles
from node_labeling.v2.label.feasible import Feasible, feasible_set
from node_labeling.v2.label.rows import label_rows, row_layouts
from node_labeling.v2.label.slider import Slider, layer_slider, split_line
from node_labeling.v2.models.candidate import Candidate
from node_labeling.v2.models.label_shape import LabelShape
from node_labeling.v2.utils.intervals import IntervalSet
from node_labeling.v2.utils.shapes import translate_many

CLEARANCE_CAP: float = 2.0
TIE_CLEARANCE: float = 1.0
LAYER_REACH: float = 1.0
TRACK_RUNS: int = 1_000_000
MARKER_MM: float = (np.sqrt(NODE_SIZE) / 2.0 + LINE_WIDTH / 2.0) * 25.4 / 72.0
DISC_GAP_MM: float = LINE_WIDTH / 2.0 * 25.4 / 72.0 + 0.1
ASSOCIATION_REACH_MM: float = 3.0
OUTLINE_FALLBACK: bool = True
TRADE_OFF: bool = True
CLEAR_FIRST: bool = True

@dataclass(eq=False)
class Track:
    '''
    A slider with its rules and its feasible positions.

    Attributes
    ----------
    slider : Slider
        slider
    rules : LabelRules
        fixed rules at the slider positions
    feasible : Feasible
        feasible positions on the slider
    '''
    slider: Slider
    rules: LabelRules
    feasible: Feasible

@dataclass(eq=False)
class SlidingLabel:
    '''
    A label with its slider and its feasible positions.

    Attributes
    ----------
    label_id : int
        label id
    node_id : Hashable
        node of the label
    label_type : LabelType
        label type
    text : str
        formatted LaTeX label
    shape : LabelShape
        label shape
    slider : Slider
        slider around the node
    rules : LabelRules
        fixed rules
    feasible : Feasible
        feasible positions on the slider
    layer : Optional[Track]
        positions on the layer line (`layer_slider`), None for general labels or
        without `Config.label_layers`
    beside : Optional[IntervalSet]
        with a layer line: the part of the outline slider beside the node (node at
        the height of the letters)
    clear_split : Optional[float]
        with `Config.marker_half_plane` 'prefer' and a layer line: the split line
        counted from the marker's top / bottom (`split_line`); outline positions
        that keep it rank before those that do not (`_samples`)
    disc : float
        disc radius of an outer node of a nested diagram (T7), 0 otherwise
    '''
    label_id: int
    node_id: Hashable
    label_type: LabelType
    text: str
    shape: LabelShape
    slider: Slider
    rules: LabelRules
    feasible: Feasible
    layer: Optional[Track] = None
    beside: Optional[IntervalSet] = None
    clear_split: Optional[float] = None
    disc: float = 0.0

def collect_labels(lattice: GraphLattice, cfg: Config) -> List[Tuple[int, Hashable, LabelType, str]]:
    '''
    All labels to place, numbered in the order general, extent, intent (per
    type in node order), as v1 numbers them. Rows are set `V2_ROW_SKIP_PT`
    closer than TeX's normal row distance (v1: `ROW_SKIP_PT`). With
    `cfg.label_aspect`, `label_rows` chooses the rows (T12), otherwise
    `format_label_text` (`k_rows` rows, as v1).

    Parameters
    ----------
    lattice : GraphLattice
        lattice structure and labels
    cfg : Config
        configuration (label types, formatting)

    Returns
    -------
    labels : List[Tuple[int, Hashable, LabelType, str]]
        (label id, node id, label type, formatted text)
    '''
    items = _items(lattice)
    labels = []
    for label_type in (LabelType.GENERAL, LabelType.EXTENT, LabelType.INTENT):
        if not cfg.label_config[label_type]:
            continue
        for nid in lattice.nodes:
            if cfg.label_aspect is None:
                text = format_label_text(cfg, ', '.join(items[label_type](nid)), label_type, V2_ROW_BREAK)
            else:
                text = label_rows(cfg, items[label_type](nid), label_type)
            if text:
                labels.append((len(labels), nid, label_type, text))
    return labels

def _items(lattice: GraphLattice) -> Dict[LabelType, Callable[[Hashable], List[str]]]:
    '''
    Parameters
    ----------
    lattice : GraphLattice
        lattice structure and labels

    Returns
    -------
    items : Dict[LabelType, Callable[[Hashable], List[str]]]
        per label type: the items of a node's label in order (the general label
        as one item, extent / intent names sorted)
    '''
    return {
        LabelType.GENERAL: lambda nid: [lattice.general(nid)] if lattice.general(nid) else [],
        LabelType.EXTENT: lambda nid: sorted(str(g) for g in lattice.extent(nid)),
        LabelType.INTENT: lambda nid: sorted(str(m) for m in lattice.intent(nid)),
    }

def prepare_labels(
        G: nx.Graph,
        labels: Iterable[Tuple[int, Hashable, LabelType, str]],
        obstacles: Obstacles,
        cfg: Config
) -> List[SlidingLabel]:
    '''
    Measure every label, build its slider and its feasible set. The node
    center keeps at least the marker radius + `NODE_GAP_MM` from the letters
    (slider node radius), so the node marker never touches the label.

    With `cfg.label_layers`, intent and extent labels also get positions on a
    layer line (`layer_slider`, the node up to `LAYER_REACH` paddings beyond the
    letters): the baseline next to the node keeps one distance from the node for
    all labels of that type at nodes of one height, the smallest at which the
    tallest (intent: deepest) letters of these labels keep the node gap. Of their
    outline slider, `place_labels` uses only the positions beside the node (node
    at the height of the letters, `beside`), so a label is either on its layer line
    or beside its node and labels in one layer share their baseline (unless the
    node association rule needs the rest of the outline, see `place_labels`).

    Half plane (T13, `cfg.marker_half_plane`): 'off' measures the
    `HALF_PLANE_SHARE` from the node center; 'hard' from the top (intent) /
    bottom (extent) of the node marker, so a label beside its node is rarely
    possible (`OUTLINE_FALLBACK` then keeps the rest of the outline); 'prefer'
    keeps the center rule as the hard limit, but positions clear of the marker
    rank first (right after the association, `SlidingLabel.clear_split`): layer
    line, then the outline above / below the marker, beside the node last.
    `cfg.edge_separation` adds the separation rule (`LabelRules`). A disc of a
    nested diagram (T7) always counts the share from its top / bottom (as with
    'hard'): its center is far from where its labels sit.

    Parameters
    ----------
    G : nx.Graph
        graph containing normalized positions
    labels : Iterable[Tuple[int, Hashable, LabelType, str]]
        (label id, node id, label type, formatted text)
    obstacles : Obstacles
        fixed obstacles
    cfg : Config
        configuration

    Returns
    -------
    labels : List[SlidingLabel]
        labels with sliders and feasible sets
    '''
    labels = list(labels)
    shapes = [LabelShape.from_tex(text, cfg) for *_, text in labels]
    depth = _layer_depth(G, [(nid, label_type, shape) for (_, nid, label_type, _), shape in zip(labels, shapes)], cfg)
    return [_sliding_label(G, lid, nid, label_type, text, shape, obstacles, cfg, depth)
            for (lid, nid, label_type, text), shape in zip(labels, shapes)]

def row_variants(
        G: nx.Graph,
        lattice: GraphLattice,
        labels: List[SlidingLabel],
        ids: Iterable[int],
        obstacles: Obstacles,
        cfg: Config
) -> Dict[int, List[SlidingLabel]]:
    '''
    Other row layouts of some labels (T12.3): `row_layouts` with up to
    `cfg.row_variants` rows fewer or more, each measured and with its slider
    and feasible set as in `prepare_labels`. On a layer line a variant keeps
    the distance of its layer (from the labels' own layouts), or more if its
    own letters need it for the node gap.

    Parameters
    ----------
    G : nx.Graph
        graph containing normalized positions
    lattice : GraphLattice
        lattice structure and labels
    labels : List[SlidingLabel]
        all labels in their own layout (`prepare_labels`)
    ids : Iterable[int]
        label ids that get variants
    obstacles : Obstacles
        fixed obstacles
    cfg : Config
        configuration (`row_variants`, row layout)

    Returns
    -------
    variants : Dict[int, List[SlidingLabel]]
        the variants per label id, nearest row count first (none without
        `cfg.label_aspect` or with `cfg.row_variants` 0)
    '''
    ids = list(ids)
    if cfg.label_aspect is None or cfg.row_variants <= 0:
        return {lid: [] for lid in ids}
    items = _items(lattice)
    by_id = {L.label_id: L for L in labels}
    depth = _layer_depth(G, [(L.node_id, L.label_type, L.shape) for L in labels], cfg)
    variants = {}
    for lid in ids:
        L = by_id[lid]
        texts = row_layouts(cfg, items[L.label_type](L.node_id), L.label_type, cfg.row_variants)[1:]
        variants[lid] = [
            _sliding_label(G, lid, L.node_id, L.label_type, text, LabelShape.from_tex(text, cfg), obstacles, cfg, depth)
            for text in texts
        ]
    return variants

def _layer_key(G: nx.Graph, nid: Hashable, label_type: LabelType) -> Tuple[LabelType, float]:
    '''
    Parameters
    ----------
    G : nx.Graph
        graph containing normalized positions
    nid : Hashable
        node of the label
    label_type : LabelType
        label type

    Returns
    -------
    key : Tuple[LabelType, float]
        layer of the label: its type and the height of its node (inner nodes of a
        nested diagram also their outer node: layers per inner diagram)
    '''
    region = G.nodes[nid].get('region')
    return (label_type, round(float(G.nodes[nid]['pos'][1]), 6)) if region is None else \
        (label_type, round(float(G.nodes[nid]['pos'][1]), 6), region)

def _layer_depth(
        G: nx.Graph,
        labels: Iterable[Tuple[Hashable, LabelType, LabelShape]],
        cfg: Config
) -> Dict[Tuple[LabelType, float], float]:
    '''
    Parameters
    ----------
    G : nx.Graph
        graph containing normalized positions
    labels : Iterable[Tuple[Hashable, LabelType, LabelShape]]
        (node id, label type, shape) of the labels
    cfg : Config
        configuration (`label_layers`)

    Returns
    -------
    depth : Dict[Tuple[LabelType, float], float]
        per layer (`_layer_key`) of intent / extent labels the deepest descent
        (intent) or the tallest ascent (extent) of its labels; empty without
        `cfg.label_layers`
    '''
    depth: Dict[Tuple[LabelType, float], float] = {}
    if cfg.label_layers:
        for nid, label_type, shape in labels:
            if label_type != LabelType.GENERAL:
                key = _layer_key(G, nid, label_type)
                d = shape.descent if label_type == LabelType.INTENT else shape.ascent
                depth[key] = max(depth.get(key, 0.0), d)
    return depth

def _sliding_label(
        G: nx.Graph,
        lid: int,
        nid: Hashable,
        label_type: LabelType,
        text: str,
        shape: LabelShape,
        obstacles: Obstacles,
        cfg: Config,
        depth: Dict[Tuple[LabelType, float], float]
) -> SlidingLabel:
    '''
    Slider, feasible set and layer line of one label (see `prepare_labels`).

    Parameters
    ----------
    G : nx.Graph
        graph containing normalized positions
    lid : int
        label id
    nid : Hashable
        node of the label
    label_type : LabelType
        label type
    text : str
        formatted LaTeX label
    shape : LabelShape
        label shape
    obstacles : Obstacles
        fixed obstacles
    cfg : Config
        configuration
    depth : Dict[Tuple[LabelType, float], float]
        letters' depth per layer (`_layer_depth`); a label of a layer in it gets
        a layer line

    Returns
    -------
    label : SlidingLabel
        label with slider and feasible set
    '''
    step, tol = SLIDER_STEP_MM / MM_PER_UNIT, SLIDER_TOL_MM / MM_PER_UNIT
    node = G.nodes[nid]['pos']
    disc = obstacles.disc(nid)
    marker = disc if disc > 0 else MARKER_MM / MM_PER_UNIT
    if disc > 0:
        # a disc (T7): the whole pad stays off its circle (`Obstacles.circle_tree`)
        node_radius = disc + DISC_GAP_MM / MM_PER_UNIT
    else:
        node_radius = max(0.0, (MARKER_MM + NODE_GAP_MM) / MM_PER_UNIT - shape.padding)
    if cfg.marker_half_plane not in ('off', 'prefer', 'hard'):
        raise ValueError(f'unknown marker_half_plane {cfg.marker_half_plane!r}, expected off, prefer or hard')
    # a disc (T7) is the drawn node itself: the share always counts from its top / bottom, not from its center
    split_offset = marker if cfg.marker_half_plane == 'hard' or disc > 0 else 0.0
    slider = Slider.build(node, shape, label_type, node_radius, split_offset)
    clearance = shape.padding * EDGE_CLEARANCE_MM / PADDING_MM
    rules = LabelRules(obstacles, nid, shape, label_type, slider, clearance, cfg.edge_separation)
    feasible = feasible_set(slider, rules, step, tol)
    layer = beside = None
    key = _layer_key(G, nid, label_type)
    if key in depth:
        own = shape.descent if label_type == LabelType.INTENT else shape.ascent
        gap = shape.padding + node_radius + max(depth[key], own)
        ls = layer_slider(node, shape, label_type, gap, LAYER_REACH * shape.padding, split_offset)
        lr = LabelRules(obstacles, nid, shape, label_type, ls, clearance, cfg.edge_separation)
        layer = Track(ls, lr, feasible_set(ls, lr, step, tol))
        _, y0, _, y1 = shape.ink.bounds
        beside = slider.heights(y0, y1)
    clear_split = split_line(shape, label_type, marker) if cfg.marker_half_plane == 'prefer' and layer is not None else None
    return SlidingLabel(lid, nid, label_type, text, shape, slider, rules, feasible, layer, beside, clear_split, disc)

def place_labels(
        labels: List[SlidingLabel],
        obstacles: Obstacles,
        association: bool = False,
        variants: Optional[Callable[[List[int]], List[SlidingLabel]]] = None
) -> Dict[int, Optional[Candidate]]:
    '''
    Choose one position per label on its feasible set, so that no two labels
    come closer than `LABEL_DISTANCE` paddings (spacers do not overlap;
    continuous version of the v1 rules L1–L3):

    1. a label with a position that no other unplaced label can reach is placed
       there (largest clearance up to `TIE_CLEARANCE` paddings, then the middle
       of the free stretch). Labels with associated positions left only take
       free associated ones, then labels with clear positions left only take
       free clear ones of these, then labels with preferred positions left
       (neighbor rule) only take free preferred ones of these, then labels with
       positions on their layer line left only take free ones there.
    2. otherwise the most constrained label (fewest feasible positions) is placed
       where it removes the fewest positions from the others: first by the
       number of labels it would leave without any position, then associated
       before not, then clear before not, then preferred before not preferred, then on the layer line
       before beside the node before elsewhere, then by the removed length (ties
       as in step 1). So none of these preferences ever costs a label its place.
       Trade-off (`TRADE_OFF`): if every position of that label takes the last
       positions of other labels, and each of these could sit better (best
       position: associated, then clear, then preferred, then harmony level), the label
       becomes an overflow label instead (one binder either way, but the better
       position is kept; step 4 may still place it).
    3. positions of other labels whose spacer meets the placed spacer are removed;
       labels without positions become overflow labels
    4. overflow retry (T6.5): a label without position is placed after all if
       every placed label in its way can slide to a free position of its own
       (each blocker moves once): fewest moves, then associated, then preferred,
       then on the layer line, then the least sliding. Repeated until nothing
       changes.
       Row variants (T12.3, `variants`): the labels still without position then
       get their other row layouts (`row_variants`), and the retry runs again
       with their positions too. A variant is taken only if no position in the
       label's own layout works; among variants the order above decides. A
       label keeps the layout it is placed in.
    5. refinement (T6.5): every placed label slides within its free positions to
       the best one by the tie order of step 1 (association, clear, preferred, on the
       layer line, capped clearance, middle), a few rounds.

    Clear positions (`Config.marker_half_plane` 'prefer', `CLEAR_FIRST`): a
    position keeps `HALF_PLANE_SHARE` of the letters beyond the top / bottom of
    the node marker. Ranked right after the association, before the neighbor rule
    (all positions count as clear otherwise).

    Node association (`association`, `_association`): a position is associated
    if the letters are at least as far from every edge not at the label's node as
    from the node marker; among the others, the one closest to that (both gaps
    as even as possible) is best. It ranks before the neighbor rule: an edge of
    the label's own node near the letters does not make it misread, an edge of
    another node does. A label with a layer line also gets the
    outline positions off its line and beside its node if none of its positions
    on the line or beside the node is associated.

    The feasible sets (outline slider and layer line) are sampled every
    `PLACEMENT_STEP_MM` (interval ends included); spacer overlaps are tested
    exactly between these samples.

    Parameters
    ----------
    labels : List[SlidingLabel]
        labels with feasible sets
    obstacles : Obstacles
        fixed obstacles (for the clearance)
    association : bool
        whether to apply the node association rule
    variants : Optional[Callable[[List[int]], List[SlidingLabel]]]
        other row layouts for the given label ids (step 4), None: none

    Returns
    -------
    placed : Dict[int, Optional[Candidate]]
        placed candidate per label id (in the layout it is placed in), None for
        overflow labels
    '''
    step = PLACEMENT_STEP_MM / MM_PER_UNIT
    K = len(labels)
    ts, pos, run_id, prefs, tracks, levels, margins = [], [], [], [], [], [], []
    per_label = (ts, pos, run_id, prefs, tracks, levels, margins)
    for L in labels:
        for lst, x in zip(per_label, _samples(L, obstacles, association, step)):
            lst.append(x)

    counts = np.array([len(t) for t in ts], dtype=int)
    start = np.concatenate([[0], np.cumsum(counts)])
    N = int(start[-1])
    owner = np.repeat(np.arange(K), counts)
    preferred = np.concatenate(prefs) if N else np.empty(0, dtype=bool)
    track = np.concatenate(tracks) if N else np.empty(0, dtype=int)
    level = np.concatenate(levels) if N else np.empty(0, dtype=int)
    assoc = np.concatenate(margins) if N else np.empty(0)
    clear_first = CLEAR_FIRST and any(L.clear_split is not None for L in labels)
    clear = level >= 1 if clear_first else np.ones(N, dtype=bool)
    spacers = np.concatenate([translate_many(L.shape.spacer, P) for L, P in zip(labels, pos)]) if N else np.empty(0, dtype=object)

    if N:
        a, b = STRtree(spacers).query(spacers, predicate='intersects')
        keep = owner[a] != owner[b]
        a, b = a[keep], b[keep]
        order = np.argsort(a, kind='stable')
        a, b = a[order], b[order]
    else:
        a = b = np.empty(0, dtype=int)
    indptr = np.searchsorted(a, np.arange(N + 1))

    alive = np.ones(N, dtype=bool)
    alive_cnt = counts.copy()
    nbr_alive = np.diff(indptr).astype(int)
    chosen: Dict[int, int] = {}
    unplaced = {k for k in range(K) if counts[k] > 0}

    def nbrs(g: int) -> np.ndarray:
        return b[indptr[g]:indptr[g + 1]]

    def kill(hs: np.ndarray):
        for h in hs:
            if alive[h]:
                alive[h] = False
                alive_cnt[owner[h]] -= 1
                nbr_alive[nbrs(h)] -= 1

    def place(k: int, g: int):
        chosen[k] = g
        unplaced.discard(k)
        kill(nbrs(g))
        kill(np.arange(start[k], start[k + 1]))
        for j in [j for j in unplaced if alive_cnt[j] == 0]:
            unplaced.discard(j)

    def clearance(k: int, gs: np.ndarray) -> np.ndarray:
        others = [(labels[j], pos[j][chosen[j] - start[j]]) for j in chosen if j != k]
        return _clearance(labels[k], pos[k][gs - start[k]], obstacles, others)

    def keys(k: int, gs: np.ndarray) -> np.ndarray:
        room = np.minimum(clearance(k, gs), TIE_CLEARANCE * labels[k].shape.padding)
        return np.column_stack([assoc[gs], clear[gs], preferred[gs], level[gs], room, _middle(ts[k], run_id[k], gs - start[k])])

    def best(k: int, gs: np.ndarray) -> int:
        return int(gs[_ranked(keys(k, gs))[0]])

    def quality(k: int) -> Tuple[int, ...]:
        gs = np.arange(start[k], start[k + 1])
        gs = gs[alive[gs]]
        if not len(gs):
            return (-1, -1, -1)
        q = np.column_stack([assoc[gs] == 0.0, clear[gs], preferred[gs], level[gs]]).astype(int)
        return tuple(int(v) for v in q[np.lexsort((q[:, 3], q[:, 2], q[:, 1], q[:, 0]))[-1]])

    def slide(g: int, hs: np.ndarray) -> np.ndarray:
        k = owner[g]
        d = np.hypot(*(pos[k][hs - start[k]] - pos[k][g - start[k]]).T)
        same = track[hs] == track[g]
        d[same] = np.abs(ts[k][hs[same] - start[k]] - ts[k][g - start[k]])
        return d

    def local_min(k: int) -> float:
        reach = 2 * CLEARANCE_CAP * labels[k].shape.padding
        x0, y0, x1, y1 = labels[k].shape.ink.bounds
        px, py = pos[k][chosen[k] - start[k]]
        near = [k]
        for j in chosen:
            if j == k:
                continue
            a0, b0, a1, b1 = labels[j].shape.ink.bounds
            qx, qy = pos[j][chosen[j] - start[j]]
            if qx + a0 <= px + x1 + reach and qx + a1 >= px + x0 - reach and qy + b0 <= py + y1 + reach and qy + b1 >= py + y0 - reach:
                near.append(j)
        return min(float(clearance(j, np.array([chosen[j]]))[0]) for j in near)

    while unplaced:
        progress = True
        while progress:
            progress = False
            for k in sorted(unplaced):
                if k not in unplaced:
                    continue
                idx = np.arange(start[k], start[k + 1])
                idx = idx[alive[idx]]
                idx = _favoured(idx, preferred, assoc, level, clear)
                free = idx[nbr_alive[idx] == 0]
                if len(free):
                    place(k, best(k, free))
                    progress = True
        if not unplaced:
            break

        k = min(unplaced, key=lambda j: (alive_cnt[j], labels[j].label_id))
        idx = np.arange(start[k], start[k + 1])
        cand = idx[alive[idx]]
        loss = np.empty((len(cand), 6))
        for c, g in enumerate(cand):
            nb = nbrs(g)
            nb = nb[alive[nb]]
            removed = np.bincount(owner[nb], minlength=K)
            hit = removed > 0
            loss[c] = (np.count_nonzero(removed[hit] == alive_cnt[hit]), assoc[g] < 0.0, not clear[g], not preferred[g],
                       2 - level[g], removed.sum())
        top = np.ones(len(cand), dtype=bool)
        for col in range(6):
            top &= loss[:, col] == loss[top, col].min()
        g = best(k, cand[top])
        if TRADE_OFF and loss[top, 0].min() >= 1:
            nb = nbrs(g)
            nb = nb[alive[nb]]
            removed = np.bincount(owner[nb], minlength=K)
            victims = [j for j in np.flatnonzero(removed) if j != k and j in unplaced and removed[j] == alive_cnt[j]]
            if victims and all(quality(j) > quality(k) for j in victims):
                # k would take the last positions of labels that sit better: k becomes the overflow label
                unplaced.discard(k)
                kill(np.arange(start[k], start[k + 1]))
                continue
        place(k, g)

    occupancy = _Occupancy(indptr, b, N)
    for g in chosen.values():
        occupancy.add(g)
    samples_of = lambda k: np.arange(start[k], start[k + 1])
    waiting = sorted((k for k in range(K) if k not in chosen and counts[k] > 0), key=lambda k: counts[k])
    _retry_overflow(chosen, occupancy, waiting, samples_of, samples_of, owner, preferred, assoc, level, slide, clear=clear)

    # row variants (T12.3): appended as labels of their own (entries K, K + 1, ...), group = their label's entry
    group = np.arange(K)
    left = [k for k in range(K) if k not in chosen]
    extra = list(variants([labels[k].label_id for k in left])) if variants is not None and left else []
    if extra:
        index = {labels[k].label_id: k for k in left}
        group = np.concatenate([group, [index[V.label_id] for V in extra]]).astype(int)
        for V in extra:
            for lst, x in zip(per_label, _samples(V, obstacles, association, step)):
                lst.append(x)
        labels = list(labels) + extra
        counts = np.array([len(t) for t in ts], dtype=int)
        start = np.concatenate([[0], np.cumsum(counts)])
        N0, N = N, int(start[-1])
        owner = np.repeat(np.arange(len(labels)), counts)
        preferred, track, level, assoc = (np.concatenate(x) for x in (prefs, tracks, levels, margins))
        clear = level >= 1 if clear_first else np.ones(N, dtype=bool)
        if N > N0:
            # pairs with a variant sample, appended after the others (their order stays as before)
            new = np.concatenate([translate_many(V.shape.spacer, P) for V, P in zip(extra, pos[K:])])
            i, j = STRtree(new).query(np.concatenate([spacers, new]), predicate='intersects')
            j = j + N0
            old = i < N0
            ea, eb = np.concatenate([i, j[old]]), np.concatenate([j, i[old]])
            keep = group[owner[ea]] != group[owner[eb]]
            a, b = np.concatenate([a, ea[keep]]), np.concatenate([b, eb[keep]])
            order = np.argsort(a, kind='stable')
            a, b = a[order], b[order]
        indptr = np.searchsorted(a, np.arange(N + 1))
        occupancy = _Occupancy(indptr, b, N)
        for g in chosen.values():
            occupancy.add(g)
        entries = {k: [k] + [K + e for e, V in enumerate(extra) if index[V.label_id] == k] for k in left}
        options = lambda k: np.concatenate([samples_of(e) for e in entries[k]])
        waiting = sorted((k for k in left if len(options(k))), key=lambda k: len(options(k)))
        _retry_overflow(chosen, occupancy, waiting, options, samples_of, owner, preferred, assoc, level, slide,
                        variant=group[owner] != owner, clear=clear)
    _refine(chosen, occupancy, samples_of, keys, local_min)

    entry = {int(group[e]): e for e in chosen}
    placed: Dict[int, Optional[Candidate]] = {}
    for k in range(K):
        if k not in entry:
            placed[labels[k].label_id] = None
            continue
        e = entry[k]
        L = labels[e]
        x, y = pos[e][chosen[e] - start[e]]
        placed[L.label_id] = Candidate(
            label_id=L.label_id, node_id=L.node_id, node_pos=L.slider.node, label_type=L.label_type,
            text=L.text, shape=L.shape, position=(float(x), float(y)), disc=L.disc
        )
    return placed

class _Occupancy:
    '''
    Occupied samples (the chosen position of every placed label) and, per
    sample, the number of occupied samples it conflicts with.
    '''
    def __init__(self, indptr: np.ndarray, nb: np.ndarray, n: int):
        self.indptr, self.nb = indptr, nb
        self.conf = np.zeros(n, dtype=int)

    def nbrs(self, g: int) -> np.ndarray:
        return self.nb[self.indptr[g]:self.indptr[g + 1]]

    def add(self, g: int):
        self.conf[self.nbrs(g)] += 1

    def remove(self, g: int):
        self.conf[self.nbrs(g)] -= 1

    def free(self, gs: np.ndarray) -> np.ndarray:
        return gs[self.conf[gs] == 0]

def _retry_overflow(
        chosen: Dict[int, int],
        occupancy: _Occupancy,
        waiting: List[int],
        options,
        samples_of,
        owner: np.ndarray,
        preferred: np.ndarray,
        assoc: np.ndarray,
        level: np.ndarray,
        slide,
        variant: Optional[np.ndarray] = None,
        clear: Optional[np.ndarray] = None
):
    '''
    Place labels without position after all, if every placed label in the way can
    slide to a free position of its own (one move per blocker). Among the
    possible positions: own row layout before a variant (T12.3), then fewest
    moves, then fewest not associated, then fewest positions that miss the
    neighbor rule, then the most on layer lines, then the least sliding.
    Updates `chosen` and `occupancy` in place.

    Parameters
    ----------
    chosen : Dict[int, int]
        chosen sample per placed label (entry); a sample is chosen for its owner
    occupancy : _Occupancy
        occupied samples
    waiting : List[int]
        labels without position, in the order they are tried
    options : Callable[[int], np.ndarray]
        samples a waiting label may take (its own, and those of its row variants)
    samples_of : Callable[[int], np.ndarray]
        sample indices of a label (entry)
    owner : np.ndarray
        label of every sample
    preferred : np.ndarray
        whether every sample passes the neighbor rule
    assoc : np.ndarray
        node association margin of every sample (0 = associated)
    level : np.ndarray
        harmony level of every sample (2 layer line, 1 beside the node, 0 elsewhere)
    slide : Callable[[int, np.ndarray], np.ndarray]
        sliding distance from a sample to other samples of its label (arc length
        on one slider, straight distance between the outline slider and the layer line)
    variant : Optional[np.ndarray]
        whether every sample belongs to a row variant (None: none does)
    clear : Optional[np.ndarray]
        whether every sample is clearly above / below the node marker (ranked after
        the association, see `place_labels`; None: all are)
    '''
    if clear is None:
        clear = np.ones(len(level), dtype=bool)
    occupied = set(chosen.values())
    waiting = list(waiting)
    changed = True
    while changed:
        changed = False
        for k in list(waiting):
            best_option = None
            for g in options(k):
                blockers = [h for h in occupancy.nbrs(g) if h in occupied]
                for h in blockers:
                    occupancy.remove(h)
                occupancy.add(g)
                moves, ok = [], True
                for h in blockers:
                    alts = occupancy.free(samples_of(owner[h]))
                    if not len(alts):
                        ok = False
                        break
                    alts = _favoured(alts, preferred, assoc, level, clear)
                    g2 = int(alts[np.argmin(slide(h, alts))])
                    occupancy.add(g2)
                    moves.append((h, g2))
                for _, g2 in moves:
                    occupancy.remove(g2)
                occupancy.remove(g)
                for h in blockers:
                    occupancy.add(h)
                if not ok:
                    continue
                key = (int(variant[g]) if variant is not None else 0,
                       len(moves), int(assoc[g] < 0.0) + sum(int(assoc[g2] < 0.0) for _, g2 in moves),
                       int(not clear[g]) + sum(int(not clear[g2]) for _, g2 in moves),
                       int(not preferred[g]) + sum(int(not preferred[g2]) for _, g2 in moves),
                       int(2 - level[g]) + sum(int(2 - level[g2]) for _, g2 in moves),
                       sum(float(slide(h, np.array([g2]))[0]) for h, g2 in moves))
                if best_option is None or key < best_option[0]:
                    best_option = (key, g, moves)
            if best_option is None:
                continue
            _, g, moves = best_option
            for h, g2 in moves:
                occupancy.remove(h)
                occupied.discard(h)
                occupancy.add(g2)
                occupied.add(g2)
                chosen[int(owner[h])] = g2
            occupancy.add(g)
            occupied.add(g)
            chosen[int(owner[g])] = int(g)
            waiting.remove(k)
            changed = True

def _refine(chosen: Dict[int, int], occupancy: _Occupancy, samples_of, keys, local_min, rounds: int = 3):
    '''
    Let every placed label slide to its best free position (tie order of the
    placement: association, clear, preferred, on the layer line, capped clearance, middle
    of the free stretch), a few rounds
    or until nothing moves. A move is kept only if it is a strict improvement for
    the label and the smallest clearance among the label and its neighbors does
    not drop (moving away from an edge must not crowd a neighbor). Updates
    `chosen` and `occupancy` in place.

    Parameters
    ----------
    chosen : Dict[int, int]
        chosen sample per placed label
    occupancy : _Occupancy
        occupied samples
    samples_of : Callable[[int], np.ndarray]
        sample indices of a label
    keys : Callable[[int, np.ndarray], np.ndarray]
        (association, clear, preferred, harmony level, capped clearance, middle) per given sample of a label
    local_min : Callable[[int], float]
        smallest clearance among a label and its neighbors at the current positions
    rounds : int
        maximal number of rounds
    '''
    for _ in range(rounds):
        moved = False
        for k in sorted(chosen):
            g0 = chosen[k]
            occupancy.remove(g0)
            free = occupancy.free(samples_of(k))
            key = keys(k, free)
            i = int(_ranked(key)[0])
            i0 = int(np.flatnonzero(free == g0)[0])
            g = int(free[i])
            if g != g0 and tuple(key[i]) > tuple(key[i0]):
                before = local_min(k)
                chosen[k] = g
                if local_min(k) < before - 1e-12:
                    chosen[k] = g = g0
            else:
                g = g0
            occupancy.add(g)
            moved |= g != g0
        if not moved:
            break

def _samples(L: SlidingLabel, obstacles: Obstacles, association: bool, step: float) -> Tuple[np.ndarray, ...]:
    '''
    The positions `place_labels` works with for one label: its tracks
    (`_tracks`) sampled every `step` (interval ends included), those that keep
    the fixed rules. With a layer line, positions off the line and not beside
    the node only if association is on, the label has positions on the line or
    beside the node and none of them is associated, or (`OUTLINE_FALLBACK`) if it
    has no position on the line or beside the node at all (e.g. with
    `Config.marker_half_plane` a label beside its node is rarely possible: it
    then keeps the rest of its outline, above / below the node off the line,
    instead of becoming an overflow label).

    Parameters
    ----------
    L : SlidingLabel
        label
    obstacles : Obstacles
        fixed obstacles (for the association)
    association : bool
        whether to apply the node association rule
    step : float
        sampling step

    Returns
    -------
    samples : Tuple[np.ndarray, ...]
        per sample: arc length on its track, drawing point (n, 2), run id
        (`TRACK_RUNS` apart per track), neighbor rule, track index, harmony level,
        association margin
    '''
    T, Ps, R, Pr, Tr, Lv = [], [], [], [], [], []
    for i, (track, level) in enumerate(_tracks(L)):
        t, rid = _sample(track.feasible, step)
        P = track.slider.positions(t) if len(t) else np.empty((0, 2))
        pref = np.zeros(len(t), dtype=bool)
        if len(t):
            ok = track.rules.base_ok(t, P)
            t, P, rid = t[ok], P[ok], rid[ok]
            pref = track.rules.neighbor_ok(t, P)
        T.append(t)
        Ps.append(P)
        R.append(rid + i * TRACK_RUNS)
        Pr.append(pref)
        Tr.append(np.full(len(t), i))
        Lv.append(np.full(len(t), level))
    T, Ps, R, Pr, Tr, Lv = (np.concatenate(x) for x in (T, Ps, R, Pr, Tr, Lv))
    margin = _association(L, Ps, obstacles) if association else np.zeros(len(T))
    if L.clear_split is not None:
        # 'prefer': layer line 2, outline positions clearly above / below the marker 1, the others (beside) 0
        y = Ps[:, 1] + L.clear_split if len(T) else np.empty(0)
        node_y = L.slider.node[1]
        clear = y >= node_y - 1e-9 if L.label_type == LabelType.INTENT else y <= node_y + 1e-9
        Lv = np.where(Lv == 2, 2, clear.astype(int))
    elif L.layer is not None:
        upper = Lv >= 1
        if upper.any():
            keep = upper | (association and not (margin[upper] == 0.0).any())
        else:
            keep = np.full(len(T), OUTLINE_FALLBACK)
        T, Ps, R, Pr, Tr, Lv, margin = (x[keep] for x in (T, Ps, R, Pr, Tr, Lv, margin))
    return T, Ps, R, Pr, Tr, Lv, margin

def _tracks(L: SlidingLabel) -> List[Tuple[Track, int]]:
    '''
    Parameters
    ----------
    L : SlidingLabel
        label

    Returns
    -------
    tracks : List[Tuple[Track, int]]
        the label's tracks with their harmony level: outline beside the node 1,
        layer line 2, rest of the outline 0 (without a layer line: the whole
        outline, level 2)
    '''
    if L.layer is None:
        return [(Track(L.slider, L.rules, L.feasible), 2)]
    rest, a = [], 0.0
    for lo, hi in L.beside:
        rest.append((a, lo))
        a = hi
    rest = IntervalSet(rest + [(a, L.slider.length)])
    part = lambda s: Feasible(L.feasible.intervals.intersection(s), L.feasible.preferred.intersection(s))
    return [(Track(L.slider, L.rules, part(L.beside)), 1), (L.layer, 2), (Track(L.slider, L.rules, part(rest)), 0)]

def _favoured(idx: np.ndarray, preferred: np.ndarray, assoc: np.ndarray, level: np.ndarray,
              clear: Optional[np.ndarray] = None) -> np.ndarray:
    '''
    Parameters
    ----------
    idx : np.ndarray
        sample indices of one label
    preferred, assoc, level : np.ndarray
        neighbor rule, association margin and harmony level of every sample
    clear : Optional[np.ndarray]
        whether every sample is clearly above / below the node marker (None: all)

    Returns
    -------
    idx : np.ndarray
        the associated samples if any, of these the clear ones if any, of these
        the preferred ones if any, of these the ones of the highest harmony level
    '''
    if (assoc[idx] == 0.0).any():
        idx = idx[assoc[idx] == 0.0]
    if clear is not None and clear[idx].any():
        idx = idx[clear[idx]]
    if preferred[idx].any():
        idx = idx[preferred[idx]]
    if len(idx):
        idx = idx[level[idx] == level[idx].max()]
    return idx

def _association(label: SlidingLabel, positions: np.ndarray, obstacles: Obstacles) -> np.ndarray:
    '''
    Node association margin: how much closer the letters are to the nearest edge
    not at the label's node than to the node marker, min(edge gap - node gap, 0);
    0 (associated) within `SHAPE_TOLERANCE_MM`. Edges farther than
    `ASSOCIATION_REACH_MM` count as that far.

    Parameters
    ----------
    label : SlidingLabel
        label
    positions : np.ndarray
        (n, 2) drawing points
    obstacles : Obstacles
        fixed obstacles

    Returns
    -------
    margin : np.ndarray
        margin per position (normalized units, <= 0)
    '''
    if not len(positions):
        return np.zeros(0)
    inks = translate_many(label.shape.ink, positions)
    marker = label.disc if label.disc > 0 else MARKER_MM / MM_PER_UNIT
    node_gap = shapely.distance(inks, shapely.points(np.asarray(label.slider.node))) - marker
    reach = ASSOCIATION_REACH_MM / MM_PER_UNIT
    edge_gap = np.full(len(positions), reach)
    i, j = obstacles.edge_tree.query(inks, predicate='dwithin', distance=reach)
    other = np.array([label.node_id not in obstacles.edge_ends[e] for e in j], dtype=bool)
    if other.any():
        np.minimum.at(edge_gap, i[other], shapely.distance(inks[i[other]], obstacles.edges[j[other]]))
    margin = np.minimum(edge_gap - node_gap, 0.0)
    margin[margin >= -SHAPE_TOLERANCE_MM / MM_PER_UNIT] = 0.0
    return margin

def _ranked(key: np.ndarray) -> np.ndarray:
    '''
    Parameters
    ----------
    key : np.ndarray
        (n, m) keys, larger is better, first column first

    Returns
    -------
    order : np.ndarray
        row indices from best to worst (stable)
    '''
    return np.lexsort(tuple(-key[:, i] for i in range(key.shape[1] - 1, -1, -1)))

def _sample(feasible: Feasible, step: float) -> Tuple[np.ndarray, np.ndarray]:
    '''
    Parameters
    ----------
    feasible : Feasible
        feasible set
    step : float
        maximal spacing

    Returns
    -------
    t : np.ndarray
        samples (interval ends included)
    run_id : np.ndarray
        index of the interval of every sample
    '''
    ts, ids = [], []
    for i, (lo, hi) in enumerate(feasible.intervals):
        t = IntervalSet([(lo, hi)]).sample(step)
        ts.append(t)
        ids.append(np.full(len(t), i))
    if not ts:
        return np.empty(0), np.empty(0, dtype=int)
    return np.concatenate(ts), np.concatenate(ids)

def _middle(t: np.ndarray, run_id: np.ndarray, sel: np.ndarray) -> np.ndarray:
    '''
    Distance of every selected sample to the nearer end of its stretch: a
    maximal run of consecutive selected samples in the same interval.

    Parameters
    ----------
    t : np.ndarray
        all samples of the label
    run_id : np.ndarray
        interval index of every sample
    sel : np.ndarray
        sorted indices of the selected samples

    Returns
    -------
    middle : np.ndarray
        distance to the nearer stretch end, per selected sample
    '''
    out = np.zeros(len(sel))
    s = 0
    for e in range(1, len(sel) + 1):
        if e == len(sel) or sel[e] != sel[e - 1] + 1 or run_id[sel[e]] != run_id[sel[e - 1]]:
            lo, hi = t[sel[s]], t[sel[e - 1]]
            out[s:e] = np.minimum(t[sel[s:e]] - lo, hi - t[sel[s:e]])
            s = e
    return out

def _clearance(
        label: SlidingLabel,
        positions: np.ndarray,
        obstacles: Obstacles,
        placed: List[Tuple[SlidingLabel, np.ndarray]]
) -> np.ndarray:
    '''
    Distance from the ink to the nearest edge, other node or placed label, capped
    at `CLEARANCE_CAP` paddings. Edges of the label's own node are measured from
    `CLEARANCE_CAP` paddings away from the node on, since they all start at the node.

    Parameters
    ----------
    label : SlidingLabel
        label
    positions : np.ndarray
        (n, 2) drawing points
    obstacles : Obstacles
        fixed obstacles
    placed : List[Tuple[SlidingLabel, np.ndarray]]
        labels placed so far with their positions

    Returns
    -------
    clearance : np.ndarray
        capped clearance per position
    '''
    p = label.shape.padding
    cap = CLEARANCE_CAP * p
    x0, y0, x1, y1 = label.shape.pad.bounds
    lo = positions.min(axis=0) + (x0 - cap, y0 - cap)
    hi = positions.max(axis=0) + (x1 + cap, y1 + cap)
    window = shapely.box(lo[0], lo[1], hi[0], hi[1])
    node = np.asarray(label.slider.node)

    obst = []
    for e in obstacles.edge_tree.query(window):
        u, v = obstacles.edge_ends[e]
        if label.node_id not in (u, v):
            obst.append(obstacles.edges[e])
            continue
        if u == v:
            continue  # the own circle of an outer node (T7)
        coords = np.asarray(obstacles.edges[e].coords)
        near, far = (coords[0], coords[1]) if u == label.node_id else (coords[1], coords[0])
        if label.disc <= 0:
            near = node
        d = np.hypot(*(far - near))
        if d > cap:
            obst.append(LineString([near + (far - near) * cap / d, far]))
    near = ((obstacles.node_xy >= lo) & (obstacles.node_xy <= hi)).all(axis=1)
    for i in np.flatnonzero(near):
        if obstacles.node_ids[i] != label.node_id:
            obst.append(shapely.points(obstacles.node_xy[i]))
    for other, P in placed:
        ox0, oy0, ox1, oy1 = other.shape.ink.bounds
        if P[0] + ox1 >= lo[0] and P[0] + ox0 <= hi[0] and P[1] + oy1 >= lo[1] and P[1] + oy0 <= hi[1]:
            obst.append(translate_many(other.shape.ink, P[None])[0])
    if not obst:
        return np.full(len(positions), cap)

    obst = np.array(obst, dtype=object)
    pads = translate_many(label.shape.pad, positions)
    d = shapely.distance(pads[:, None], obst[None, :]) + p
    inside = d <= p
    if inside.any():
        i, j = np.nonzero(inside)
        inks = translate_many(label.shape.ink, positions[i])
        d[i, j] = shapely.distance(inks, obst[j])
    return np.minimum(d.min(axis=1), cap)
