# Node Labeling
This repository implements a two-phase algorithm for labeling line diagrams of ordered sets.

## Usage

### Install via PyPI
Install the package from [PyPI](https://pypi.org/project/node-labeling/) using pip.

```bash
pip install node-labeling
```

Execute the layout generation using the `node-labeling` command.
```bash
node-labeling
```

### Install from source
Clone the repository and initialize the environment. uv will automatically create a virtual
environment and sync dependencies based on the pyproject.toml.

```bash
uv sync
```

Execute the layout generation using uv run to ensure the correct environment context.
```bash
uv run node-labeling
```

The script will prompt you for a path to a `.graphml` file. Each node needs `x`/`y` position data,
and optionally `general` data as a plain string and `extent`/`intent` label data (`;`-separated
names).
To export the final layout to a PDF add the `--export` flag.
```bash
uv run node-labeling --export
```
The `--export` flag also works with the PyPI install:
```bash
node-labeling --export
```
Choose the algorithm version with `--version` (`2` by default, `1` for the original algorithm).
```bash
uv run node-labeling --version 1
```

### Use as a library
Node Labeling can also be called directly from Python via `node_labeling.label`.

```python
from node_labeling import label

# graphml is a path to a .graphml file
labels = label('path/to/graph.graphml')
```

By default `label` returns the final label placement for every node as a dict mapping label id to
the label model of the chosen version: `LabelCandidate` in version 1, `Candidate` in version 2 (`position` = drawing point of
the text, `ink`/`pad` shapes, `overflow`, and the `binder` of an overflow label: `binder.end` is the dot, `None` if it could not be placed). Pass `export=True` to instead write the final layout to a PDF in `figs/`.
```python
label('path/to/graph.graphml', export=True)
```

Pass a `Config` instance to override any parameter listed below.
```python
from node_labeling import label
from node_labeling.utils.config import Config

labels = label('path/to/graph.graphml', cfg=Config(top_k=200))
```

## Configuration
| Category | Parameter | Description |
| :--- | :--- | :--- |
| **Pipeline** | `version` | Algorithm version: `2` (default) or `1` (original) |
| **Dev Mode** | `plot` | Whether to plot intermediate steps |
| | `runtime` | Whether to display runtime information |
| **Data** | `label_config` | Label configuration |
| **Visualize** | `font_size` | Font size for labels |
| | `k_rows` | Number of rows for layout (version 1, and version 2 with `label_aspect=None`) |
| | `max_row_chars` | Maximum characters per row; labels this short stay in one row |
| | `label_aspect` | Version 2: rows of balanced width (in mm, preferably broken between items), their number chosen so the label's width / height is closest to this value. `None` gives `k_rows` rows as in version 1 |
| | `max_rows` | Most rows of a label with `label_aspect` (version 2) |
| | `min_rows` | Fewest rows of a label longer than `max_row_chars` with `label_aspect` (version 2) |
| | `row_variants` | A label that finds no position at its node, or no place with a binder, also tries its rows with up to this many rows fewer or more (with `label_aspect`; version 2, 0: never) |
| | `padding_mm` | Label padding in mm (version 2). `None` scales 1.45 mm at 8 pt with the font size |
| | `label_layers` | Labels above (below) nodes of one height share the baseline of their last (first) row; a label that does not fit there sits beside its node (version 2) |
| | `node_association` | A label at its node keeps every other edge at least as far from its letters as its node; where that is impossible, both gaps are made as even as possible (version 2) |
| | `edge_separation` | No edge may run between a label at its node and the node; such a label gets a binder instead (version 2) |
| | `marker_half_plane` | Where "above / below the node" is measured from (version 2): `'off'` 75 % of the letters beyond the node centre; `'prefer'` (default) the same limit, but positions with 75 % beyond the top / bottom of the drawn node come first; `'hard'` only those (more labels get binders) |
| | `diagram_outline` | What counts as inside the diagram for overflow labels and outer nodes (version 2): `'faces'` (default) the outer face of the drawing, `'alpha'` the alpha shape, which also covers empty notches between outer edges |
| **Grid**| `grid_step` | Grid step size |
| | `min_label_dist` | Minimum label distance from drawing |
| | `max_label_dist` | Maximum label distance from drawing |
| | `top_k` | Top k labels to consider |
| **Weights (cost)** | `w_align` | Anchor alignment |
| | `w_angle` | Natural angle |
| | `w_boundary` | Close to polygon boundary |
| | `w_binder` | Length of binding line |
| | `w_binder_intersect` | Penalty for binder intersecting another label |
| | `w_binder_cross` | Penalty for crossing binding lines |
| | `w_tight_overlap` | Penalty for ink overlaps |
| | `w_overlap` | Penalty for padding overlaps |
| | `w_padding` | Penalty for padding |
| | `w_miss` | Penalty for unplaced label |
| | `w_type` | Penalty for label type mismatch |
| **Hungarian Solver** | `max_hungarian_iterations` | Maximum iterations for the Hungarian solver |
| | `max_hungarian_fixes` | Maximum fixes for the Hungarian solver |
| | `iter_penalty_multiplier` | Multiplier for penalties in each iteration of the Hungarian solver |
| **Forces** | `w_inner_proximity` | Weight for pushing away from internal drawing |
| | `w_global_proximity` | Weight for pushing away from other overflow labels |
| | `w_spring` | Weight for pulling toward node |
| | `w_binder_dodge` | Weight for pushing binder away from fixed labels |
| | `w_half_plane` | Weight for keeping labels in the correct half plane |
| | `force_iterations` | Number of iterations for force refinement |
| | `force_step_size` | Step size for force refinement |
| | `min_binder_length` | Minimum length for binding lines |
| **Curved binders** | `curved_binders` | Allow Bézier binders where the straight one has a conflict (version 2) |
| | `max_binder_bend` | Largest angle between binder chord and end tangents in degrees (version 2) |
| | `w_binder_bend` | Cost of the bend of a curved binder, per radian (version 2) |
| | `w_binder_s` | Extra cost of an S-shaped binder (version 2) |
| **Overflow labels** | `overflow_radius_mm` | Search radius around the node for labels that do not fit at their node (version 2) |
| | `w_overflow_balance` | Weight of crowding around an overflow label (less than 5 mm free space on a side, squared), so it keeps room to its neighbours and sits in the middle of tight gaps (version 2) |
| | `overflow_inside_mm` | Cost of an overflow label position inside the diagram, in mm (version 2) |
| | `fallback_moves` | A label that finds no free position with a binder may move up to this many of the overflow labels that block it most (they are placed again around it; version 2, 0: never) |
| | `routed_binders` | Last fallback for a label that still has no binder: a binder found by path finding through the diagram, crossing edges at right angles and keeping clear of letters and nodes (version 2) |

## License
Shield: [![CC BY 4.0][cc-by-shield]][cc-by]

This work is licensed under a
[Creative Commons Attribution 4.0 International License][cc-by].

[![CC BY 4.0][cc-by-image]][cc-by]

[cc-by]: http://creativecommons.org/licenses/by/4.0/
[cc-by-image]: https://i.creativecommons.org/l/by/4.0/88x31.png
[cc-by-shield]: https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg