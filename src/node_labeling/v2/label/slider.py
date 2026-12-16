import numpy as np
import shapely

from dataclasses import dataclass
from typing import Tuple

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

from node_labeling.models.label_type import LabelType
from node_labeling.utils.constants import MM_PER_UNIT, SHAPE_TOLERANCE_MM
from node_labeling.v2.models.label_shape import LabelShape
from node_labeling.v2.utils.intervals import IntervalSet

HALF_PLANE_SHARE: float = 0.75
LAYER_NEAR_ROW: bool = True
NEAR_ROW_PT: float = 1.0

@dataclass(frozen=True, eq=False)
class Slider:
    '''
    All drawing points of a label at which its node lies on the pad outline,
    restricted to the arc that the label type allows (normalized units).

    A drawing point p puts the node on the outline point q (relative to the
    drawing point) if p = node - q, so the slider is the outline arc reflected
    through the node. It is parameterized by the arc length t of the outline,
    t in [0, length]. With a node radius r the outline is the pad grown by r,
    so the node center keeps padding + r from the letters.

    Attributes
    ----------
    node : Tuple[float, float]
        node position
    arc : LineString
        outline arc, relative to the drawing point
    closed : bool
        whether the arc is the whole outline (general labels)
    split_y : float
        height of the label's split line (`split_line`), relative to the
        drawing point: an intent (extent) label keeps its node at or below
        (above) it
    '''
    node: Tuple[float, float]
    arc: LineString
    closed: bool
    split_y: float

    @classmethod
    def build(cls, node: Tuple[float, float], shape: LabelShape, label_type: LabelType, node_radius: float = 0.0,
              split_offset: float = 0.0) -> 'Slider':
        '''
        Parameters
        ----------
        node : Tuple[float, float]
            node position
        shape : LabelShape
            label shape
        label_type : LabelType
            general (whole outline), intent (label above the node) or extent (below)
        node_radius : float
            distance the node center keeps to the pad outline
        split_offset : float
            the share is counted from this far above (intent) / below (extent) the
            node center, e.g. the marker radius (`split_line`)

        Returns
        -------
        slider : Slider
            slider of the label around its node
        '''
        split_y = split_line(shape, label_type, split_offset)
        outline = shape.pad if node_radius <= 0 else _grow_outline(shape.pad, node_radius)
        arc, closed = slider_arc(outline, label_type, split_y)
        return cls(node=(float(node[0]), float(node[1])), arc=arc, closed=closed, split_y=split_y)

    @property
    def length(self) -> float:
        '''
        Returns
        -------
        length : float
            arc length of the slider
        '''
        return self.arc.length

    def local(self, t: np.ndarray) -> np.ndarray:
        '''
        Parameters
        ----------
        t : np.ndarray
            arc lengths

        Returns
        -------
        q : np.ndarray
            (n, 2) outline points, relative to the drawing point
        '''
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return shapely.get_coordinates(shapely.line_interpolate_point(self.arc, t))

    def positions(self, t: np.ndarray) -> np.ndarray:
        '''
        Parameters
        ----------
        t : np.ndarray
            arc lengths

        Returns
        -------
        positions : np.ndarray
            (n, 2) drawing points that put the node on the outline at t
        '''
        return np.asarray(self.node) - self.local(t)

    def position(self, t: float) -> Tuple[float, float]:
        '''
        Parameters
        ----------
        t : float
            arc length

        Returns
        -------
        position : Tuple[float, float]
            drawing point that puts the node on the outline at t
        '''
        x, y = self.positions(t)[0]
        return float(x), float(y)

    def nearest_t(self, position: Tuple[float, float]) -> float:
        '''
        Parameters
        ----------
        position : Tuple[float, float]
            any drawing point

        Returns
        -------
        t : float
            arc length of the slider position closest to it
        '''
        return float(self.arc.project(Point(self.node[0] - position[0], self.node[1] - position[1])))

    def heights(self, lo: float, hi: float) -> IntervalSet:
        '''
        Parameters
        ----------
        lo, hi : float
            height range, relative to the drawing point

        Returns
        -------
        t : IntervalSet
            arc lengths at which the node lies in that height range (e.g. the
            height of the letters: the label beside its node)
        '''
        c = np.asarray(self.arc.coords, dtype=float)
        seg = np.hypot(*np.diff(c, axis=0).T)
        t0 = np.concatenate([[0.0], np.cumsum(seg)])
        out = []
        for i, ((_, y0), (_, y1)) in enumerate(zip(c[:-1], c[1:])):
            if y0 == y1:
                if lo <= y0 <= hi:
                    out.append((t0[i], t0[i + 1]))
                continue
            a, b = sorted(((lo - y0) / (y1 - y0), (hi - y0) / (y1 - y0)))
            a, b = max(a, 0.0), min(b, 1.0)
            if a <= b:
                out.append((t0[i] + a * seg[i], t0[i] + b * seg[i]))
        return IntervalSet(out)

def layer_slider(node: Tuple[float, float], shape: LabelShape, label_type: LabelType, gap: float, reach: float,
                 split_offset: float = 0.0) -> Slider:
    '''
    Drawing points of a label on its layer line: the baseline of the row next to
    the node (intent: last row, label above the node; extent: first row, label
    below) keeps the vertical distance `gap` from the node, so labels of one type at
    nodes of one height share that line. The node may be anywhere above (below) the
    letters of that row (`LAYER_NEAR_ROW`; else of the whole label) and up to `reach`
    beyond their ends. A straight slider, parameterized by arc length like the
    outline slider.

    Parameters
    ----------
    node : Tuple[float, float]
        node position
    shape : LabelShape
        label shape
    label_type : LabelType
        intent or extent
    gap : float
        vertical distance from the node to the baseline next to it
    reach : float
        how far the node may be beyond the ends of the letters (horizontally)
    split_offset : float
        see `Slider.build`

    Returns
    -------
    slider : Slider
        straight slider of the label
    '''
    x0, x1 = near_row_x(shape, label_type) if LAYER_NEAR_ROW else (shape.ink.bounds[0], shape.ink.bounds[2])
    y = shape.last_baseline - gap if label_type == LabelType.INTENT else shape.first_baseline + gap
    arc = LineString([(x0 - reach, y), (x1 + reach, y)])
    return Slider(node=(float(node[0]), float(node[1])), arc=arc, closed=False,
                  split_y=split_line(shape, label_type, split_offset))

def near_row_x(shape: LabelShape, label_type: LabelType) -> Tuple[float, float]:
    '''
    Horizontal extent of the letters of the row next to the node: the last row of
    an intent label (above the node), the first row of an extent label. A row is
    cut at `NEAR_ROW_PT` beyond its baseline, where the next row's letters cannot
    reach (rows are `V2_ROW_SKIP_PT` closer than TeX's normal distance, so their
    letters may touch the neighbouring row's baseline).

    Parameters
    ----------
    shape : LabelShape
        label shape
    label_type : LabelType
        intent or extent

    Returns
    -------
    x0, x1 : Tuple[float, float]
        left and right end of that row's letters, relative to the drawing point
        (the whole label's for one row or without baselines)
    '''
    x0, y0, x1, y1 = shape.ink.bounds
    if shape.baselines is None or abs(shape.first_baseline - shape.last_baseline) < 1e-12:
        return x0, x1
    d = NEAR_ROW_PT * 25.4 / 72.0 / MM_PER_UNIT
    if label_type == LabelType.INTENT:
        band = shapely.box(x0 - 1.0, y0 - 1.0, x1 + 1.0, shape.last_baseline + d)
    else:
        band = shapely.box(x0 - 1.0, shape.first_baseline + d, x1 + 1.0, y1 + 1.0)
    row = shape.ink.intersection(band)
    if row.is_empty:
        return x0, x1
    r0, _, r1, _ = row.bounds
    return r0, r1

def _grow_outline(pad: Polygon, r: float) -> Polygon:
    '''
    Parameters
    ----------
    pad : Polygon
        pad outline
    r : float
        distance

    Returns
    -------
    grown : Polygon
        pad grown by r (round joins), simplified, without holes
    '''
    grown = pad.buffer(r).simplify(SHAPE_TOLERANCE_MM / MM_PER_UNIT)
    return Polygon(grown.exterior)

def split_line(shape: LabelShape, label_type: LabelType, offset: float = 0.0) -> float:
    '''
    Height that separates the label's side of the node from the other side:
    `HALF_PLANE_SHARE` of the letters' height lie above it (intent) or below it
    (extent), so a label on the node's side reads as above (below) the node and
    not as next to it (0.5: the center line). General labels: the center line.
    The node center keeps `offset` from it: with the marker radius the share
    counts from the top (intent) / bottom (extent) of the drawn node.

    Parameters
    ----------
    shape : LabelShape
        label shape
    label_type : LabelType
        label type
    offset : float
        distance between the node center and the line the share counts from

    Returns
    -------
    split_y : float
        height relative to the drawing point at or below (intent) / above
        (extent) which the node center lies
    '''
    _, y0, _, y1 = shape.ink.bounds
    rest = (1.0 - HALF_PLANE_SHARE) * (y1 - y0)
    if label_type == LabelType.INTENT:
        return y0 + rest - offset
    if label_type == LabelType.EXTENT:
        return y1 - rest + offset
    return (y0 + y1) / 2.0

def slider_arc(pad: Polygon, label_type: LabelType, split_y: float) -> Tuple[LineString, bool]:
    '''
    Part of the pad outline on which the node may lie.

    - general: the whole outline
    - intent (label above the node): the part at or below the split line
      (`split_line`), i.e. the lower outline plus the lower part of both sides,
      so most of the label stays above the node
    - extent (label below the node): the part at or above the split line

    Multi-row outlines can cross the split line more than twice (steps between
    rows of different length). The arc runs between the outermost crossings,
    through the lowest (intent) or highest (extent) outline point.

    Parameters
    ----------
    pad : Polygon
        pad outline, relative to the drawing point
    label_type : LabelType
        label type
    split_y : float
        split line height

    Returns
    -------
    arc : LineString
        counter-clockwise outline arc
    closed : bool
        whether the arc is the whole outline
    '''
    ring = LineString(shapely.orient_polygons(pad).exterior.coords)
    if label_type == LabelType.GENERAL:
        return ring, True

    coords = np.asarray(ring.coords)
    seg_len = np.hypot(*np.diff(coords, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg_len)])
    above = coords[:, 1] > split_y
    crossings = []
    for i in np.flatnonzero(above[:-1] != above[1:]):
        (x0, y0), (x1, y1) = coords[i], coords[i + 1]
        f = (split_y - y0) / (y1 - y0)
        crossings.append((x0 + f * (x1 - x0), s[i] + f * seg_len[i]))
    if len(crossings) < 2:
        return ring, True

    s_left = min(crossings)[1]
    s_right = max(crossings)[1]
    extreme = np.argmin(coords[:-1, 1]) if label_type == LabelType.INTENT else np.argmax(coords[:-1, 1])
    s_ext = s[extreme]
    total = ring.length

    def forward(a: float, b: float) -> LineString:
        if a <= b:
            return substring(ring, a, b)
        head = np.asarray(substring(ring, a, total).coords)
        tail = np.asarray(substring(ring, 0.0, b).coords)
        return LineString(np.vstack([head, tail[1:]]))

    def on_forward(a: float, b: float, x: float) -> bool:
        return (x - a) % total <= (b - a) % total

    if on_forward(s_left, s_right, s_ext):
        return forward(s_left, s_right), False
    return forward(s_right, s_left), False
