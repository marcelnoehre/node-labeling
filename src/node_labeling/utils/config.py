from dataclasses import dataclass, field
from typing import Dict, Optional

from node_labeling.models.label_type import LabelType

@dataclass
class Config:
    # pipeline
    version: int = 2
    # dev mode
    plot: bool = False
    runtime: bool = True
    # data
    label_config: Dict[LabelType, bool] = field(default_factory=lambda: {
        LabelType.GENERAL: True,
        LabelType.EXTENT:  True,
        LabelType.INTENT:  True
    })
    # visualization
    font_size: str = r'\footnotesize'
    k_rows: int = 2
    max_row_chars: int = 10
    label_aspect: Optional[float] = 4.0 # rows chosen so width / height is closest to this (version 2; None: k_rows)
    max_rows: int = 6                   # most rows of a label with label_aspect (version 2)
    min_rows: int = 2                   # fewest rows of a label over max_row_chars with label_aspect (version 2)
    row_variants: int = 1               # labels without position try up to this many rows fewer / more (version 2; 0: off)
    padding_mm: Optional[float] = None
    label_layers: bool = True           # labels above / below nodes of one height share a baseline (version 2)
    node_association: bool = True       # labels at their node keep other edges at least as far as their node (version 2)
    edge_separation: bool = True        # no edge between a label at its node and the node, else a binder (version 2)
    marker_half_plane: str = 'prefer'   # labels clearly above / below the node marker: 'off', 'prefer' or 'hard' (version 2)
    diagram_outline: str = 'faces'      # inside of the diagram: 'faces' (outer face of the drawing) or 'alpha' (alpha shape) (version 2)
    # grid
    grid_step: float = 0.5
    min_label_dist: float = 1.0
    max_label_dist: float = 2.0
    top_k: int = 100
    # weights (cost)
    w_align: float = 1.0                # anchor alignment
    w_angle: float = 0.5                # natural angle
    w_boundary: float = 3.0             # close to polygon boundary
    w_binder: float = 10.0              # length of binding line
    w_binder_intersect: float = 100.0   # penalty for binder intersecting another label
    w_binder_cross: float = 8.0         # penalty for crossing binding lines
    w_tight_overlap: float = 80.0       # penalty for ink overlaps 
    w_overlap: float = 10.0             # penalty for padding overlaps
    w_padding: float = 5.0              # penalty for padding
    w_miss: float = 1e6                 # penalty for unplaced label
    w_type: float = 100.0               # penalty for labels in the wrong half space
    # hungarian solver
    max_hungarian_iterations: int = 50
    max_hungarian_fixes: int = 3
    iter_penalty_multiplier: float = 2.0
    # weights (forces)
    w_inner_proximity: float = 5.0      # push away from internal drawing
    w_global_proximity: float = 5.0     # push away from other overflow labels
    w_spring: float = 1.0               # pull toward node
    w_binder_dodge: float = 5.0         # push binder away from fixed labels
    w_half_plane: float = 5.0           # keep labels in the correct half plane
    # force refinement
    force_iterations: int = 10000
    force_step_size: float = 0.1
    force_tolerance: float = 1e-4
    min_binder_length: float = 0.25
    # curved binders (version 2)
    curved_binders: bool = True
    max_binder_bend: float = 45.0       # largest angle between binder chord and end tangents (degrees)
    w_binder_bend: float = 3.0          # bend of a curved binder (per radian)
    w_binder_s: float = 2.0             # extra for S-shaped binders
    # overflow labels in free space (version 2)
    overflow_radius_mm: float = 40.0    # search radius around the node
    w_overflow_balance: float = 2.0     # weight of crowding (less than 5 mm free space on a side)
    overflow_inside_mm: float = 2.0     # cost of a position inside the diagram (mm)
    fallback_moves: int = 3             # most blocking overflow labels moved for a label without position (0: none)
    routed_binders: bool = True         # last fallback: binders found by path finding through the diagram (version 2)
    # nested line diagrams (version 2)
    nested_node_mm: float = 10.0        # distance of the two closest inner nodes of one outer node (mm), sets the scale
