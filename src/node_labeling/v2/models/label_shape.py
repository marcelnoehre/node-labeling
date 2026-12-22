import math
import numpy as np
import shapely

from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Optional, Tuple
from shapely import affinity
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from node_labeling.utils.config import Config
from node_labeling.utils.constants import (
    DOT_GAP_MM, EDGE_CLEARANCE_MM, LABEL_DISTANCE, MM_PER_UNIT, PADDING_FONT_PT, PADDING_MM, SHAPE_TOLERANCE_MM, V2_BINDER_DOT_SIZE
)
from node_labeling.v2.label.shape import measure_baselines, measure_label_shape, font_size_pt

@dataclass(frozen=True, eq=False)
class LabelShape:
    '''
    Geometry of one label text, relative to the point where the text is drawn
    (normalized units).

    Attributes
    ----------
    ink : BaseGeometry
        union of the glyph outlines, holes filled
    pad : Polygon
        ink grown by the padding with round joins: every outline point is
        `padding` away from the ink, so a node on the outline keeps that
        distance to the letters
    padding : float
        padding (normalized units)
    baselines : Optional[Tuple[float, float]]
        heights of the baselines of the first and the last row, None if unknown
        (then the top and the bottom of the letters stand in for them)
    '''
    ink: BaseGeometry
    pad: Polygon
    padding: float
    baselines: Optional[Tuple[float, float]] = None

    @classmethod
    def from_tex(cls, tex: str, cfg: Config) -> 'LabelShape':
        '''
        Measure a formatted label and build its shape (cached per text and padding).

        Parameters
        ----------
        tex : str
            formatted LaTeX label
        cfg : Config
            configuration (font size, padding)

        Returns
        -------
        shape : LabelShape
            ink and pad shape
        '''
        return _label_shape(tex, padding_mm(cfg))

    @classmethod
    def from_ink(cls, ink: BaseGeometry, padding: float, baselines: Optional[Tuple[float, float]] = None) -> 'LabelShape':
        '''
        Build the shape around a given ink geometry.

        Parameters
        ----------
        ink : BaseGeometry
            ink geometry (normalized units)
        padding : float
            padding (normalized units)
        baselines : Optional[Tuple[float, float]]
            baselines of the first and the last row (normalized units)

        Returns
        -------
        shape : LabelShape
            ink and pad shape
        '''
        return cls(ink=ink, pad=_grow(ink, padding), padding=padding, baselines=baselines)

    @property
    def first_baseline(self) -> float:
        '''
        Returns
        -------
        y : float
            baseline of the first row (top of the letters if unknown)
        '''
        return self.baselines[0] if self.baselines else self.ink.bounds[3]

    @property
    def last_baseline(self) -> float:
        '''
        Returns
        -------
        y : float
            baseline of the last row (bottom of the letters if unknown)
        '''
        return self.baselines[1] if self.baselines else self.ink.bounds[1]

    @property
    def ascent(self) -> float:
        '''
        Returns
        -------
        ascent : float
            height of the letters above the baseline of the first row
        '''
        return self.ink.bounds[3] - self.first_baseline

    @property
    def descent(self) -> float:
        '''
        Returns
        -------
        descent : float
            depth of the letters below the baseline of the last row
        '''
        return self.last_baseline - self.ink.bounds[1]

    def exp_box(self, nodes: np.ndarray) -> np.ndarray:
        '''
        Box Q of the exp shape (`exp`) for node positions: one padding into every
        direction whose side of the label does not face the node.

        A side faces the node if the node lies beyond that side of the ink
        bounding box (below the bottom: bottom, left of the left edge: left, both:
        the lower-left corner). Q = [x0, x1] × [y0, y1] has 0 on the facing sides
        and ±padding on the others, e.g. node below: [-p, p] × [0, p], lower-left
        corner: [0, p] × [0, p], beside the left side: [0, p] × [-p, p]. A node
        inside the ink bounding box faces no side, so Q = [-p, p] × [-p, p].

        Parameters
        ----------
        nodes : np.ndarray
            (n, 2) node positions, relative to the drawing point

        Returns
        -------
        boxes : np.ndarray
            (n, 4) boxes (x0, y0, x1, y1)
        '''
        nodes = np.asarray(nodes, dtype=float).reshape(-1, 2)
        bx0, by0, bx1, by1 = self.ink.bounds
        p = self.padding
        return np.column_stack([
            np.where(nodes[:, 0] < bx0, 0.0, -p),
            np.where(nodes[:, 1] < by0, 0.0, -p),
            np.where(nodes[:, 0] > bx1, 0.0, p),
            np.where(nodes[:, 1] > by1, 0.0, p),
        ])

    def exp(self, node: Tuple[float, float]) -> Polygon:
        '''
        Pad grown by one padding on every side that does not face the node, so
        nothing sits right beside or behind the label and its node assignment
        stays unambiguous.

        The exp shape is the Minkowski sum pad ⊕ Q with the box Q of `exp_box`:
        at a side position (node below) the pad grows on the top, the left and the
        right, at a corner position (node at the lower left) on the top and the
        right.

        Parameters
        ----------
        node : Tuple[float, float]
            node position, relative to the drawing point

        Returns
        -------
        exp : Polygon
            expanded shape, relative to the drawing point
        '''
        x0, y0, x1, y1 = self.exp_box(np.array([node]))[0]
        return _sweep_box(self.pad, x0, y0, x1, y1)

    @cached_property
    def spacer(self) -> Polygon:
        '''
        Ink grown by half the minimal distance between two labels
        (`LABEL_DISTANCE` paddings): two labels keep that distance iff their
        spacers do not overlap. Clearly more than the distance between the rows
        of one label, so two stacked labels do not read as one; less than 2
        paddings, which round pads could not meet at a shared node.

        Returns
        -------
        spacer : Polygon
            grown ink, relative to the drawing point
        '''
        return _grow(self.ink, LABEL_DISTANCE * self.padding / 2.0)

    @cached_property
    def dot_ring(self) -> Polygon:
        '''
        Outline on which the binder dot of an overflow label sits: the ink grown
        by the dot radius + `DOT_GAP_MM` (at most the padding), so the dot is
        beside the real letters.

        Returns
        -------
        ring : Polygon
            grown ink, relative to the drawing point
        '''
        dot_mm = math.sqrt(V2_BINDER_DOT_SIZE) / 2.0 * 25.4 / 72.0
        return _grow(self.ink, min((dot_mm + DOT_GAP_MM) / MM_PER_UNIT, self.padding))

    def solid(self, clearance: float) -> BaseGeometry:
        '''
        The label as a solid block for lines passing by: the letters with the gaps
        between letters, words and rows closed, grown by the clearance. Made by
        shrinking the pad (whose gaps are closed) back by padding − clearance, so
        no line passes between the letters of one label.

        Parameters
        ----------
        clearance : float
            distance to the letters (normalized units, at most the padding)

        Returns
        -------
        solid : BaseGeometry
            solid label block, relative to the drawing point
        '''
        solid = self.pad.buffer(-(self.padding - clearance))
        return solid if not solid.is_empty else self.ink.buffer(clearance)

    @cached_property
    def body(self) -> BaseGeometry:
        '''
        `solid` at the edge clearance (`EDGE_CLEARANCE_MM`, scaled like the padding).

        Returns
        -------
        body : BaseGeometry
            solid label block, relative to the drawing point
        '''
        return self.solid(self.padding * EDGE_CLEARANCE_MM / PADDING_MM)

    @cached_property
    def pad_hull(self) -> Polygon:
        '''
        Returns
        -------
        hull : Polygon
            convex hull of the pad (cheap proxy for soft forces)
        '''
        return self.pad.convex_hull

    @cached_property
    def overflow_exp(self) -> Polygon:
        '''
        Expanded shape of an overflow label (attached by a binder): the same
        margin on every side, ink grown by √2 · padding (as v1's overflow boxes).

        Returns
        -------
        exp : Polygon
            expanded shape, relative to the drawing point
        '''
        return _grow(self.ink, math.sqrt(2) * self.padding)

def padding_mm(cfg: Config) -> float:
    '''
    Label padding in mm: `cfg.padding_mm`, or `PADDING_MM` scaled with the font size.

    Parameters
    ----------
    cfg : Config
        configuration

    Returns
    -------
    padding : float
        padding in mm
    '''
    if cfg.padding_mm is not None:
        return cfg.padding_mm
    return PADDING_MM * font_size_pt(cfg.font_size) / PADDING_FONT_PT

@lru_cache(maxsize=None)
def _label_shape(tex: str, pad_mm: float) -> LabelShape:
    '''
    Cached body of `LabelShape.from_tex`.

    Parameters
    ----------
    tex : str
        formatted LaTeX label
    pad_mm : float
        padding in mm

    Returns
    -------
    shape : LabelShape
        ink and pad shape (normalized units)
    '''
    ink = affinity.scale(measure_label_shape(tex), 1.0 / MM_PER_UNIT, 1.0 / MM_PER_UNIT, origin=(0, 0))
    first, last = measure_baselines(tex)
    return LabelShape.from_ink(ink, pad_mm / MM_PER_UNIT, (first / MM_PER_UNIT, last / MM_PER_UNIT))

def _grow(ink: BaseGeometry, distance: float) -> Polygon:
    '''
    One hole-free polygon around the ink at the given distance (round joins).

    The padding is larger than letter and row gaps, so the buffer is a single
    polygon. If not, gaps are closed (buffer out and back in) until it is.

    Parameters
    ----------
    ink : BaseGeometry
        ink geometry
    distance : float
        buffer distance

    Returns
    -------
    grown : Polygon
        simplified outline, holes dropped
    '''
    grown = ink.buffer(distance)
    close = distance
    while grown.geom_type != 'Polygon' and close < 100 * distance:
        grown = ink.buffer(distance + close).buffer(-close)
        close *= 2
    if grown.geom_type != 'Polygon':
        grown = grown.convex_hull
    grown = Polygon(grown.exterior).simplify(SHAPE_TOLERANCE_MM / MM_PER_UNIT)
    return Polygon(grown.exterior)

def _sweep_box(poly: Polygon, x0: float, y0: float, x1: float, y1: float) -> Polygon:
    '''
    Minkowski sum of a polygon and the axis-parallel box [x0, x1] × [y0, y1]
    (which contains the origin), i.e. the area the polygon covers while moving
    anywhere in that box.

    Every point of the sum outside the polygon lies on an edge moved by a vector
    of the box, so the sum is the polygon plus one hull (edge ⊕ box) for each
    edge that faces a box corner.

    Parameters
    ----------
    poly : Polygon
        hole-free polygon
    x0, y0, x1, y1 : float
        box bounds, x0 <= 0 <= x1 and y0 <= 0 <= y1

    Returns
    -------
    swept : Polygon
        swept polygon
    '''
    if max(-x0, x1, -y0, y1) < 1e-12:
        return poly
    ring = np.asarray(shapely.orient_polygons(poly).exterior.coords)
    a, b = ring[:-1], ring[1:]
    corners = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    normal = np.column_stack([b[:, 1] - a[:, 1], a[:, 0] - b[:, 0]])
    front = (normal @ corners.T).max(axis=1) > 1e-15
    a, b = a[front], b[front]
    pts = np.concatenate([a[:, None, :] + corners, b[:, None, :] + corners], axis=1)
    hulls = shapely.convex_hull(shapely.multipoints(pts))
    hulls = hulls[shapely.get_type_id(hulls) == 3]
    swept = shapely.union_all([poly, *hulls])
    if swept.geom_type != 'Polygon':
        swept = max(getattr(swept, 'geoms', [swept]), key=lambda g: g.area)
    return Polygon(swept.exterior)
