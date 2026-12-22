from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

class GraphLattice:
    '''
    Lattice structure, positions, and node labels loaded directly from a
    graphml file (nodes carry `x`/`y` data and optionally `general` data as a
    plain string and `extent`/`intent` data as `;`-separated strings; edges
    are the cover relations, directed from parent to child).

    Nested line diagrams (T7): a graph attribute `outer_radius` (radius of every
    outer node, in the coordinates of `x`/`y`); inner nodes carry `parent` (their
    outer node) and `x`/`y` relative to its centre, and optionally `filled`
    (bool, default True: drawn filled, else hollow). `positions` are absolute.
    '''

    def __init__(self, path: str):
        '''
        Parameters
        ----------
        path : str
            Path to the graphml file.
        '''
        self._G = nx.read_graphml(path, node_type=int)
        self.nodes: List[int] = list(self._G.nodes)
        self.outer_radius: Optional[float] = self._G.graph.get('outer_radius')
        self.parent: Dict[int, int] = {
            nid: int(data['parent']) for nid, data in self._G.nodes(data=True) if data.get('parent') is not None
        }
        self.nested: bool = self.outer_radius is not None or bool(self.parent)
        if self.nested:
            self._check_nesting()
        self.positions: Dict[int, Tuple[float, float]] = {}
        for nid, data in self._G.nodes(data=True):
            x, y = float(data['x']), float(data['y'])
            if nid in self.parent:
                px, py = self._G.nodes[self.parent[nid]]['x'], self._G.nodes[self.parent[nid]]['y']
                x, y = x + float(px), y + float(py)
            self.positions[nid] = (x, y)

    def _check_nesting(self):
        '''
        Validate a nested line diagram (T7): a positive `outer_radius`, every
        `parent` an outer node (no deeper nesting), every edge between two outer
        nodes or between two inner nodes of the same outer node.

        Raises
        ------
        ValueError : if the nesting is invalid
        '''
        if self.outer_radius is None or not float(self.outer_radius) > 0:
            raise ValueError(f'nested line diagram needs a positive graph attribute outer_radius, got {self.outer_radius!r}')
        self.outer_radius = float(self.outer_radius)
        for nid, p in self.parent.items():
            if p not in self._G:
                raise ValueError(f'node {nid}: parent {p} is not a node')
            if p in self.parent:
                raise ValueError(f'node {nid}: parent {p} is an inner node itself (only one level of nesting)')
        for u, v in self._G.edges:
            if self.parent.get(u) != self.parent.get(v):
                raise ValueError(f'edge {u}-{v}: must join two outer nodes or two inner nodes of the same outer node')

    def outer_nodes(self) -> List[int]:
        '''
        Returns
        -------
        outer : List[int]
            nodes without parent (all nodes of a plain diagram)
        '''
        return [n for n in self.nodes if n not in self.parent]

    def inner_nodes(self, outer: int) -> List[int]:
        '''
        Parameters
        ----------
        outer : int
            outer node id

        Returns
        -------
        inner : List[int]
            inner nodes drawn inside that outer node
        '''
        return [n for n in self.nodes if self.parent.get(n) == outer]

    def filled(self, nid: int) -> bool:
        '''
        Parameters
        ----------
        nid : int
            Node id.

        Returns
        -------
        filled : bool
            whether the node is drawn filled (nested diagrams: a realized inner node; default True)
        '''
        return bool(self._G.nodes[nid].get('filled', True))

    def cover_relations(self) -> List[Tuple[int, int]]:
        '''
        Returns
        -------
        cover_relations : List[Tuple[int, int]]
            Edges of the Hasse diagram, directed from parent to child.
        '''
        return list(self._G.edges)

    def children(self, nid: int) -> List[int]:
        '''
        Parameters
        ----------
        nid : int
            Node id.

        Returns
        -------
        children : List[int]
            Direct child node ids.
        '''
        return list(self._G.successors(nid))

    def parents(self, nid: int) -> List[int]:
        '''
        Parameters
        ----------
        nid : int
            Node id.

        Returns
        -------
        parents : List[int]
            Direct parent node ids.
        '''
        return list(self._G.predecessors(nid))

    def neighbors(self, nid: int) -> List[int]:
        '''
        Parameters
        ----------
        nid : int
            Node id.

        Returns
        -------
        neighbors : List[int]
            Children, then parents; the adjacent nodes if the graph is undirected.
        '''
        if self._G.is_directed():
            return self.children(nid) + self.parents(nid)
        return list(self._G.neighbors(nid))

    def general(self, nid: int) -> str:
        '''
        Parameters
        ----------
        nid : int
            Node id.

        Returns
        -------
        general : str
            General label text for this node.
        '''
        return self._G.nodes[nid].get('general', '')

    def extent(self, nid: int) -> Set[str]:
        '''
        Parameters
        ----------
        nid : int
            Node id.

        Returns
        -------
        extent : Set[str]
            Object names newly introduced at this node.
        '''
        return self._labels(nid, 'extent')

    def intent(self, nid: int) -> Set[str]:
        '''
        Parameters
        ----------
        nid : int
            Node id.

        Returns
        -------
        intent : Set[str]
            Attribute names newly introduced at this node.
        '''
        return self._labels(nid, 'intent')

    def _labels(self, nid: int, key: str) -> Set[str]:
        raw = self._G.nodes[nid].get(key, '')
        return {s for s in raw.split(';') if s}
