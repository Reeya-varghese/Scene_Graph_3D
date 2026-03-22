"""SceneGraph — the top-level container for a 3D Scene Graph.

A ``SceneGraph`` is constructed from a nested dictionary (or loaded from a
JSON file) that describes a building, its rooms, the objects in those rooms,
and optionally sub-parts of objects or frontier regions.

Example dictionary structure::

    {
        "type": "building",
        "id": "building_1",
        "label": "Residential Building",
        "attributes": {"floor_count": 3, "function": "residential"},
        "children": [
            {
                "type": "room",
                "id": "room_1",
                "label": "Kitchen",
                "attributes": {"size": [4.0, 3.5, 2.8]},
                "children": [
                    {
                        "type": "object",
                        "id": "obj_1",
                        "label": "Table",
                        "attributes": {"color": "brown", "material": "wood"},
                        "children": [
                            {
                                "type": "object_part",
                                "id": "part_1",
                                "label": "Table Top",
                                "attributes": {}
                            }
                        ]
                    }
                ]
            }
        ]
    }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scene_graph_3d.nodes import BaseNode, Building, Frontier, Object, ObjectPart, Room, create_node


class SceneGraph:
    """A 3D Scene Graph constructed from a hierarchical description.

    Parameters
    ----------
    root : Building
        The root building node.
    """

    def __init__(self, root: Building) -> None:
        self._root = root
        # Build a flat lookup table for O(1) access by id.
        self._nodes: dict[str, BaseNode] = {}
        self._index(root)

    # -- Construction --------------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SceneGraph:
        """Build a ``SceneGraph`` from a nested dictionary.

        Parameters
        ----------
        data : dict
            A nested dictionary whose top-level entry describes a building.
            See module docstring for the expected format.

        Returns
        -------
        SceneGraph
        """
        root = cls._build_node(data)
        if not isinstance(root, Building):
            raise TypeError(
                f"Root node must be of type 'building', got {type(root).__name__!r}."
            )
        return cls(root)

    @classmethod
    def load_from_json(cls, path: str | Path) -> SceneGraph:
        """Load a ``SceneGraph`` from a JSON file.

        Parameters
        ----------
        path : str or Path
            Path to a JSON file containing the nested building description.

        Returns
        -------
        SceneGraph
        """
        path = Path(path)
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)

    # -- Properties ----------------------------------------------------------

    @property
    def root(self) -> Building:
        """Return the root Building node."""
        return self._root

    @property
    def nodes(self) -> dict[str, BaseNode]:
        """Return a mapping of ``{node_id: node}`` for every node in the graph."""
        return dict(self._nodes)

    @property
    def rooms(self) -> list[Room]:
        """Return all Room nodes."""
        return [n for n in self._nodes.values() if isinstance(n, Room)]

    @property
    def objects(self) -> list[Object]:
        """Return all Object nodes."""
        return [n for n in self._nodes.values() if isinstance(n, Object)]

    @property
    def object_parts(self) -> list[ObjectPart]:
        """Return all ObjectPart nodes."""
        return [n for n in self._nodes.values() if isinstance(n, ObjectPart)]

    @property
    def frontiers(self) -> list[Frontier]:
        """Return all Frontier nodes."""
        return [n for n in self._nodes.values() if isinstance(n, Frontier)]

    # -- Query helpers -------------------------------------------------------

    def get_node(self, node_id: str) -> BaseNode | None:
        """Look up a node by its id. Returns ``None`` if not found."""
        return self._nodes.get(node_id)

    def find_by_label(self, label: str, case_sensitive: bool = False) -> list[BaseNode]:
        """Return all nodes whose label matches *label*.

        Parameters
        ----------
        label : str
            The label to search for.
        case_sensitive : bool
            If ``False`` (default), comparison is case-insensitive.
        """
        target = label if case_sensitive else label.lower()
        return [
            n
            for n in self._nodes.values()
            if (n.label if case_sensitive else n.label.lower()) == target
        ]

    # -- Statistics ----------------------------------------------------------

    def summary(self) -> dict[str, int]:
        """Return a count of each node type in the graph.

        Returns
        -------
        dict[str, int]
            E.g. ``{"Building": 1, "Room": 3, "Object": 12, ...}``.
        """
        counts: dict[str, int] = {}
        for node in self._nodes.values():
            key = type(node).__name__
            counts[key] = counts.get(key, 0) + 1
        return counts

    @property
    def num_nodes(self) -> int:
        """Total number of nodes in the graph."""
        return len(self._nodes)

    # -- Display -------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"SceneGraph(root={self._root.label!r}, "
            f"nodes={self.num_nodes}, "
            f"rooms={len(self.rooms)}, "
            f"objects={len(self.objects)})"
        )

    def __str__(self) -> str:
        return self._root.tree_str()

    # -- Internal helpers ----------------------------------------------------

    @classmethod
    def _build_node(cls, data: dict[str, Any]) -> BaseNode:
        """Recursively construct a node (and its children) from a dict."""
        node = create_node(
            node_type=data["type"],
            id=data["id"],
            label=data.get("label", ""),
            attributes=data.get("attributes", {}),
        )
        for child_data in data.get("children", []):
            child = cls._build_node(child_data)
            node.add_child(child)
        return node

    def _index(self, node: BaseNode) -> None:
        """Populate the flat ``_nodes`` lookup from the tree."""
        if node.id in self._nodes:
            raise ValueError(f"Duplicate node id: {node.id!r}")
        self._nodes[node.id] = node
        for child in node.children:
            self._index(child)
