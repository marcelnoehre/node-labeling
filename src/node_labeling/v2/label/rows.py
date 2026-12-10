import math

from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import matplotlib
from matplotlib import dviread
from matplotlib.texmanager import TexManager

from node_labeling.label.formatter import _format_row, _split_words
from node_labeling.models.label_type import LabelType
from node_labeling.utils.config import Config
from node_labeling.utils.constants import V2_ROW_BREAK
from node_labeling.v2.label.shape import PT_TO_MM, measure_baselines

ITEM_SEPARATOR: str = ','
MEASURE_SKIP_PT: float = 30.0
INNER_BREAK_COST: float = 0.25

def label_rows(cfg: Config, items: Sequence[str], label_type: LabelType) -> str:
    '''
    Set a label in the rows whose shape is closest to `cfg.label_aspect`
    (T12, option A).

    The items are joined with ", " (a general label is one item). A label of
    at most `cfg.max_row_chars` characters stays in one row. Otherwise, for
    every row count from `cfg.min_rows` up to `cfg.max_rows`, the words are split into rows of
    balanced width (`_split`: sum of squared row widths relative to the mean
    width, plus `INNER_BREAK_COST` for every break inside an item), and the
    row count whose width / height (height = rows × row distance) is closest
    to `cfg.label_aspect` (on a log scale, plus `INNER_BREAK_COST` for every
    break inside an item) is taken; ties go to fewer rows.
    Widths are the TeX advance widths of the words (`_word_widths`), so rows
    are balanced in mm, not in characters.

    Parameters
    ----------
    cfg : Config
        configuration (font size, `label_aspect`, `min_rows`, `max_rows`, `max_row_chars`)
    items : Sequence[str]
        items of the label in order (extent / intent names, or the general label)
    label_type : LabelType
        general, extent, or intent

    Returns
    -------
    formatted_label : str
        LaTeX formatted label, rows separated by `V2_ROW_BREAK` (as
        `format_label_text`)
    '''
    return row_layouts(cfg, items, label_type, 0)[0]

def row_layouts(cfg: Config, items: Sequence[str], label_type: LabelType, spread: int) -> List[str]:
    '''
    The label as `label_rows` sets it, then set in the other row counts up to
    `spread` rows fewer or more (T12.3): nearest first, fewer before more, at
    least one row, at most `cfg.max_rows` rows and one word per row. Each row
    count is split as in `label_rows` (`_split`). A label of one word has no
    other layout.

    Parameters
    ----------
    cfg : Config
        configuration (font size, `label_aspect`, `min_rows`, `max_rows`, `max_row_chars`)
    items : Sequence[str]
        items of the label in order (extent / intent names, or the general label)
    label_type : LabelType
        general, extent, or intent
    spread : int
        most rows fewer or more than the label's own row count

    Returns
    -------
    formatted_labels : List[str]
        LaTeX formatted labels (as `label_rows`), the own layout first
    '''
    words, ends = [], []
    for k, item in enumerate(items):
        tokens = _split_words(str(item))
        if not tokens:
            continue
        if k < len(items) - 1:
            tokens[-1] += ITEM_SEPARATOR
        words.extend(tokens)
        ends.append(len(words))
    if not words:
        return ['']
    plain = ' '.join(words)
    one_row = len(words) <= 1 or len(plain) <= cfg.max_row_chars or cfg.max_rows <= 1
    top = min(cfg.max_rows, len(words))
    if one_row and (spread <= 0 or top <= 1):
        return [_format_row(cfg, plain, label_type)]

    widths, space = _word_widths(cfg.font_size, label_type, tuple(words))
    inner = set(range(1, len(words))) - set(ends)
    if one_row:
        r, splits = 1, []
    else:
        pitch = _row_pitch(cfg.font_size)
        best: Optional[Tuple[float, int, List[int]]] = None
        for r in range(max(1, min(cfg.min_rows, cfg.max_rows, len(words))), top + 1):
            splits = _split(widths, space, r, inner)
            bounds = [0] + splits + [len(words)]
            width = max(_row_width(widths, space, i, j) for i, j in zip(bounds, bounds[1:]))
            cost = abs(math.log(width / (r * pitch) / cfg.label_aspect)) + INNER_BREAK_COST * len(inner.intersection(splits))
            if best is None or cost < best[0] - 1e-9:
                best = (cost, r, splits)
        _, r, splits = best
    layouts = [_set_rows(cfg, words, splits, label_type)]
    for d in range(1, spread + 1):
        for q in (r - d, r + d):
            if 1 <= q <= top:
                layouts.append(_set_rows(cfg, words, _split(widths, space, q, inner), label_type))
    return layouts

def _set_rows(cfg: Config, words: Sequence[str], splits: Sequence[int], label_type: LabelType) -> str:
    '''
    Parameters
    ----------
    cfg : Config
        configuration (font size)
    words : Sequence[str]
        words of the label
    splits : Sequence[int]
        index of the first word of rows 2..r (empty: one row)
    label_type : LabelType
        general, extent, or intent

    Returns
    -------
    formatted_label : str
        LaTeX formatted label, rows separated by `V2_ROW_BREAK`
    '''
    if not splits:
        return _format_row(cfg, ' '.join(words), label_type)
    bounds = [0] + list(splits) + [len(words)]
    rows = [_format_row(cfg, ' '.join(words[i:j]), label_type) for i, j in zip(bounds, bounds[1:])]
    joined = f' {V2_ROW_BREAK} '.join(rows)
    return rf'\begin{{tabular}}{{@{{}}c@{{}}}}{joined}\end{{tabular}}'

def _row_width(widths: Sequence[float], space: float, i: int, j: int) -> float:
    '''
    Parameters
    ----------
    widths : Sequence[float]
        advance width of every word (mm)
    space : float
        interword space (mm)
    i, j : int
        the row holds words i to j - 1

    Returns
    -------
    width : float
        width of the row (mm)
    '''
    return sum(widths[i:j]) + (j - i - 1) * space

def _split(widths: Sequence[float], space: float, r: int, inner: set) -> List[int]:
    '''
    Split the words into exactly r rows of balanced width: minimize the sum of
    (row width / mean row width)² plus `INNER_BREAK_COST` for every break in
    `inner`. Complexity O(r n²).

    Parameters
    ----------
    widths : Sequence[float]
        advance width of every word (mm)
    space : float
        interword space (mm)
    r : int
        number of rows (≤ number of words)
    inner : set
        word indices a break before which falls inside an item

    Returns
    -------
    splits : List[int]
        index of the first word of rows 2..r
    '''
    n = len(widths)
    if r <= 1:
        return []
    mean = (sum(widths) + (n - r) * space) / r
    seg = lambda i, j: (_row_width(widths, space, i, j) / mean) ** 2
    INF = float('inf')
    dp = [[INF] * (n + 1) for _ in range(r + 1)]
    par = [[-1] * (n + 1) for _ in range(r + 1)]
    dp[0][0] = 0.0
    for q in range(1, r + 1):
        for j in range(q, n - (r - q) + 1):
            for i in range(q - 1, j):
                prev = dp[q - 1][i]
                if prev == INF:
                    continue
                cost = prev + seg(i, j) + (INNER_BREAK_COST if i in inner else 0.0)
                if cost < dp[q][j]:
                    dp[q][j], par[q][j] = cost, i
    splits, j = [], n
    for q in range(r, 1, -1):
        j = par[q][j]
        splits.append(j)
    return splits[::-1]

@lru_cache(maxsize=None)
def _word_widths(font_size: str, label_type: LabelType, words: Tuple[str, ...]) -> Tuple[List[float], float]:
    '''
    TeX advance widths of the words, as they are set in a label, from one TeX
    run: every word in its own row (rows `MEASURE_SKIP_PT` apart, so
    superscripts stay with their row), plus "x x" and "xx" for the interword
    space. Falls back to widths proportional to the characters if the rows
    cannot be told apart (a word without glyphs).

    Parameters
    ----------
    font_size : str
        LaTeX font size command (`Config.font_size`)
    label_type : LabelType
        general, extent, or intent
    words : Tuple[str, ...]
        words of the label

    Returns
    -------
    widths, space : Tuple[List[float], float]
        advance width of every word and the interword space (mm)
    '''
    cfg = Config(font_size=font_size)
    rows = [_format_row(cfg, w, label_type) for w in (*words, 'x x', 'xx')]
    tex = r'\begin{tabular}{@{}l@{}}' + f' \\\\[{MEASURE_SKIP_PT:g}pt] '.join(rows) + r'\end{tabular}'
    with dviread.Dvi(TexManager.make_dvi(tex, float(matplotlib.rcParams['font.size'])), 72) as dvi:
        page, = dvi
    clusters: List[list] = []
    for t in page.text:
        if not clusters or abs(t.y - clusters[-1][0]) > MEASURE_SKIP_PT / 2:
            clusters.append([t.y, []])
        clusters[-1][1].append(t)
    if len(clusters) != len(rows):
        per_char = 0.5 * float(matplotlib.rcParams['font.size']) * PT_TO_MM
        return [len(w) * per_char for w in words], per_char
    adv = [max(t.x + t.width for t in g) - min(t.x for t in g) for _, g in clusters]
    xs = lambda g: sorted(t.x for t in g)
    space = xs(clusters[-2][1])[1] - xs(clusters[-1][1])[1]
    return [a * PT_TO_MM for a in adv[:-2]], space * PT_TO_MM

@lru_cache(maxsize=None)
def _row_pitch(font_size: str) -> float:
    '''
    Distance between the baselines of two rows set with `V2_ROW_BREAK`.

    Parameters
    ----------
    font_size : str
        LaTeX font size command (`Config.font_size`)

    Returns
    -------
    pitch : float
        row distance (mm)
    '''
    cfg = Config(font_size=font_size)
    row = _format_row(cfg, 'x', LabelType.EXTENT)
    first, last = measure_baselines(rf'\begin{{tabular}}{{@{{}}c@{{}}}}{row} {V2_ROW_BREAK} {row}\end{{tabular}}')
    return first - last
