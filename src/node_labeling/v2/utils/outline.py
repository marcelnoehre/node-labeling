from typing import Hashable, List

import networkx as nx
import numpy as np
import shapely

from scipy.spatial import KDTree
from shapely.geometry import Polygon
from shapely.validation import make_valid

def face_outline(G: nx.Graph, bounded_faces: List[List[Hashable]], fallback: List[Hashable]) -> List[Hashable]:
    '''
    Outline of the drawing: the boundary walk of the union of its bounded faces
    (the outer face), instead of the alpha shape, which also covers empty notches
    between the outer edges (`Config.diagram_outline`).

    Parameters
    ----------
    G : nx.Graph
        planarized graph containing normalized positions
    bounded_faces : List[List[Hashable]]
        boundary walk of every bounded face
    fallback : List[Hashable]
        outline used if the faces do not form one polygon (no faces, or parts that
        meet in single nodes): the alpha shape

    Returns
    -------
    outline : List[Hashable]
        nodes along the outline
    '''
    polys = []
    for face in bounded_faces:
        poly = Polygon([G.nodes[n]['pos'] for n in face])
        polys.append(poly if poly.is_valid else make_valid(poly))
    if not polys:
        return fallback
    union = shapely.union_all(polys)
    if not isinstance(union, Polygon) or union.is_empty:
        return fallback
    nodes = list(G.nodes())
    points = np.array([G.nodes[n]['pos'] for n in nodes], dtype=float)
    _, idx = KDTree(points).query(np.asarray(union.exterior.coords)[:-1])
    walk = [nodes[i] for i in idx]
    return [n for i, n in enumerate(walk) if n != walk[i - 1]] if len(walk) > 1 else walk
