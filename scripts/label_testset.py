'''
Label the test set with v1 and v2 and cache the layouts for the comparison notebook (`notebooks/compare_v1_v2.ipynb`).

For every drawing `data/test/labeled/<category>/<name>.graphml` and every variant, one process writes

    data/test/results/<variant>/<category>/<name>.json    the final layout as geometry (mm), runtime, settings
    data/test/results/<variant>/<category>/<name>.pdf     the drawing

Variants:
    v1          v1 with the label padding of v2 (`padding_mm(cfg)`: 1.45 mm for every `\\footnotesize` label) instead of
                its own formula (`v1/utils/geometry.py::label_padding`, from the height of the text box)
    v1-native   v1 as it is
    v2          v2 as it is
    v2-no-layers  v2 without shared baselines (`label_layers=False`); only on request, not needed by most of the notebook

v1 is not changed: the padding is replaced at runtime in this script. Both versions get the default `Config`.
The letters of both versions are measured by the same function (glyph outlines, `v2/label/shape.py`), at the point where
the version draws the text, so all distances in the cache compare like with like.

    uv run python scripts/label_testset.py                                    # everything that is not cached yet
    uv run python scripts/label_testset.py --variants v1 v2 --categories m4   # a part
    uv run python scripts/label_testset.py --names forum_romanum --force      # again
'''
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[1]
LABELED = REPO / 'data' / 'test' / 'labeled'
RESULTS = REPO / 'data' / 'test' / 'results'
VARIANTS = ('v1', 'v2', 'v1-native')
EXTRA_VARIANTS = ('v2-no-layers',)


def patch_v1_padding(cfg):
    '''
    Let v1 use the padding of v2 in every place that computes one.
    '''
    import node_labeling.v1.label.generate_candidates as candidates
    import node_labeling.v1.label.generate_overflow as overflow
    import node_labeling.v1.models.label_candidate as model
    import node_labeling.v1.utils.geometry as geometry
    from node_labeling.utils.constants import MM_PER_UNIT
    from node_labeling.v2.models.label_shape import padding_mm

    padding = padding_mm(cfg) / MM_PER_UNIT
    for module in (geometry, candidates, overflow, model):
        assert hasattr(module, 'label_padding')
        module.label_padding = lambda ink_h, rows: padding
    return padding * MM_PER_UNIT


def _points(points) -> List[List[float]]:
    return [[round(float(x), 5), round(float(y), 5)] for x, y in points]


def _record_v1(direct: Dict, overflow: Dict, mm: float) -> List[Dict]:
    '''
    Returns
    -------
    labels : List[Dict]
        the labels of a v1 layout, in mm
    '''
    from node_labeling.models.anchor import AnchorType
    from node_labeling.v1.utils.geometry import label_rows

    placed = {}
    for lid, candidates in direct.items():
        if candidates:
            assert len(candidates) == 1, f'label {lid}: {len(candidates)} candidates left'
            placed[lid] = (candidates[0], 'node')
    for lid, c in overflow.items():
        assert lid not in placed
        placed[lid] = (c, 'unplaced' if c.anchor.anchor_type == AnchorType.O else 'overflow')
    labels = []
    for lid, (c, status) in sorted(placed.items()):
        (x0, y0), _, (x1, y1), _ = c.ink_bbox_corners
        (px0, _), _, _, _ = c.pad_bbox_corners
        binder = None
        if status == 'overflow':
            binder = {'kind': 'straight', 'line': [c.node_id, c.anchor.pos]}
        labels.append(dict(id=lid, node=c.node_id, type=c.label_type.name, tex=c.text, rows=label_rows(c.text),
                           status=status, position=[(x0 + x1) / 2 * mm, (y0 + y1) / 2 * mm], anchor=c.anchor.anchor_type.name,
                           box=[v * mm for v in (x0, y0, x1, y1)], binder=binder))
    return labels


def _record_v2(direct: Dict, overflow: Dict, mm: float) -> List[Dict]:
    '''
    Returns
    -------
    labels : List[Dict]
        the labels of a v2 layout, in mm
    '''
    from node_labeling.utils.constants import V2_ROW_BREAK

    labels = []
    for lid, c in sorted({**direct, **overflow}.items()):
        status = 'node' if lid in direct else 'overflow' if c.binder is not None else 'unplaced'
        binder = None
        if status == 'overflow':
            binder = {'kind': c.binder.kind, 'line': list(c.binder.line.coords), 'bend': c.binder.bend}
        labels.append(dict(id=lid, node=c.node_id, type=c.label_type.name, tex=c.text,
                           rows=len(c.text.split(V2_ROW_BREAK)), status=status,
                           position=[v * mm for v in c.position], binder=binder))
    return labels


def label_one(variant: str, path: Path, results: Path):
    '''
    Label one drawing and write its JSON and PDF.
    '''
    import networkx as nx
    from shapely import affinity, to_wkt
    from node_labeling.utils.config import Config
    from node_labeling.utils.constants import MM_PER_UNIT
    v2 = variant.startswith('v2')
    if v2:
        import node_labeling.v2.pipeline as pipeline
    else:
        import node_labeling.v1.pipeline as pipeline

    cfg = Config(version=2 if v2 else 1, runtime=False, label_layers=variant != 'v2-no-layers')
    padding = patch_v1_padding(cfg) if variant == 'v1' else None
    category, name = path.parent.name, path.stem
    out = results / variant / category / name
    out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(name=name, category=category, variant=variant, padding_mm=padding, ok=False,
                  commit=subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip())

    captured = {}
    draw = pipeline.plot_graph

    def capture(G, nodes, relations, output_path, **kwargs):
        # the only plot is the export at the end of the pipeline: the layout is final, drawing is not timed
        captured.update(end=time.perf_counter(), cpu=time.process_time(), G=G, nodes=nodes, relations=relations,
                        direct=kwargs.get('label_candidates', {}), overflow=kwargs.get('overflow_candidates', {}))
        draw(G, nodes, relations, output_path=str(out.with_suffix('.pdf')), **kwargs)
    pipeline.plot_graph = capture

    start, cpu = time.perf_counter(), time.process_time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            pipeline.label(str(path), cfg, export=True)
            result['ok'] = True
        except Exception as error:
            result['error'] = f'{type(error).__name__}: {error}'
            traceback.print_exc()
    result['runtime_s'] = captured.get('end', time.perf_counter()) - start
    result['cpu_s'] = captured.get('cpu', time.process_time()) - cpu
    result['warnings'] = sorted({str(w.message) for w in caught})

    if result['ok']:
        from node_labeling.v2.label.shape import measure_label_shape
        G, mm = captured['G'], MM_PER_UNIT
        result['nodes'] = {n: [v * mm for v in G.nodes[n]['pos']] for n in captured['nodes']}
        result['edges'] = [list(e) for e in captured['relations']]
        result['crossings'] = G.number_of_nodes() - len(captured['nodes'])
        record = _record_v2 if v2 else _record_v1
        result['labels'] = record(captured['direct'], captured['overflow'], mm)
        source = nx.read_graphml(path, node_type=int)
        for label in result['labels']:
            label['text'] = source.nodes[label['node']][label['type'].lower()]
            # letters where the text is drawn, in mm
            ink = affinity.translate(measure_label_shape(label['tex']), *label['position'])
            label['ink'] = to_wkt(ink, rounding_precision=4)
            if label['binder']:
                line = label['binder']['line']
                ends = [G.nodes[p]['pos'] if isinstance(p, int) else p for p in line]
                label['binder']['line'] = _points([(x * mm, y * mm) for x, y in ends])
    out.with_suffix('.json').write_text(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description='Label the test set with v1 and v2 and cache the layouts')
    parser.add_argument('--variants', nargs='+', choices=VARIANTS + EXTRA_VARIANTS, default=list(VARIANTS))
    parser.add_argument('--categories', nargs='+', default=sorted(p.name for p in LABELED.iterdir()))
    parser.add_argument('--names', nargs='+', help='only these drawings')
    parser.add_argument('--jobs', type=int, default=12)
    parser.add_argument('--timeout', type=float, default=6 * 3600, help='seconds per drawing')
    parser.add_argument('--force', action='store_true', help='also what is cached already')
    parser.add_argument('--results', type=Path, default=RESULTS, help='output directory')
    parser.add_argument('--one', nargs=2, metavar=('VARIANT', 'GRAPHML'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        label_one(args.one[0], Path(args.one[1]).resolve(), args.results.resolve())
        return

    tasks = []
    for category in args.categories:
        for path in (LABELED / category).glob('*.graphml'):
            if args.names and path.stem not in args.names:
                continue
            for variant in args.variants:
                target = args.results.resolve() / variant / category / f'{path.stem}.json'
                if args.force or not target.exists():
                    tasks.append((path.stat().st_size, variant, path, target))
    tasks.sort(key=lambda t: -t[0])  # large drawings first

    # one thread per process, so the runtimes depend little on how many run at once
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def run(task):
        _, variant, path, target = task
        start = time.perf_counter()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)
        try:
            done = subprocess.run([sys.executable, __file__, '--results', str(args.results.resolve()),
                                   '--one', variant, str(path)], env=env, cwd=scratch,
                                  capture_output=True, text=True, timeout=args.timeout)
            log, note = done.stdout + done.stderr, f'exit {done.returncode}'
        except subprocess.TimeoutExpired:
            log, note = '', 'timeout'
            target.write_text(json.dumps(dict(name=path.stem, category=path.parent.name, variant=variant, ok=False,
                                              error='timeout', runtime_s=args.timeout)))
        if not target.exists() or not json.loads(target.read_text())['ok']:
            note += ' FAILED\n' + log[-2000:]
        print(f'{variant:10} {path.parent.name}/{path.stem}: {note}, {time.perf_counter() - start:.0f} s', flush=True)
    # the pipelines create an empty `figs/` where they run
    with tempfile.TemporaryDirectory() as scratch, ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, tasks))


if __name__ == '__main__':
    main()
