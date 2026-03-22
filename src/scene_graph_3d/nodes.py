"""Node classes for the 3D Scene Graph.

Each layer in the scene graph hierarchy is represented by a dedicated node class.
All nodes inherit from a common ``BaseNode`` that provides shared functionality
such as unique identification, attribute storage, and parent/child navigation.

Hierarchy (top → bottom):
    Building → Room → Object → ObjectPart
    Additionally, ``Frontier`` nodes represent unexplored or boundary regions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class BaseNode:
    """Base class for all scene graph nodes.

    Parameters
    ----------
    id : str
        Unique identifier for this node.
    label : str
        Human-readable label (e.g., "kitchen", "chair").
    attributes : dict[str, Any]
        Arbitrary semantic attributes (color, material, area, ...).
    """

    id: str
    label: str
    attributes: dict[str, Any] = field(default_factory=dict)

    # Relationships — set after construction by the SceneGraph builder.
    _parent: BaseNode | None = field(default=None, repr=False, compare=False)
    _children: list[BaseNode] = field(default_factory=list, repr=False, compare=False)

    # -- Relationship helpers ------------------------------------------------

    @property
    def parent(self) -> BaseNode | None:
        """Return the parent node, or ``None`` for the root."""
        return self._parent

    @property
    def children(self) -> list[BaseNode]:
        """Return a list of direct child nodes."""
        return list(self._children)

    def add_child(self, child: BaseNode) -> None:
        """Attach *child* under this node and set its parent back-reference."""
        child._parent = self
        self._children.append(child)

    def descendants(self) -> Iterator[BaseNode]:
        """Yield all descendants in depth-first order."""
        for child in self._children:
            yield child
            yield from child.descendants()

    @property
    def depth(self) -> int:
        """Return the depth of this node in the tree (root = 0)."""
        level = 0
        node = self._parent
        while node is not None:
            level += 1
            node = node._parent
        return level

    # -- Display -------------------------------------------------------------

    def __str__(self) -> str:
        kind = type(self).__name__
        return f"{kind}(id={self.id!r}, label={self.label!r})"

    def tree_str(self, indent: int = 0) -> str:
        """Return a pretty-printed tree string rooted at this node."""
        lines = ["  " * indent + str(self)]
        for child in self._children:
            lines.append(child.tree_str(indent + 1))
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Concrete node types
# ---------------------------------------------------------------------------


@dataclass
class Building(BaseNode):
    """Root node representing an entire building.

    Typical attributes: ``floor_count``, ``function`` (residential / commercial),
    ``area``, ``shape``.
    """

    @property
    def rooms(self) -> list[Room]:
        """Return all direct child Room nodes."""
        return [c for c in self._children if isinstance(c, Room)]

    @property
    def all_objects(self) -> list[Object]:
        """Return every Object node in the building, across all rooms."""
        return [n for n in self.descendants() if isinstance(n, Object)]


@dataclass
class Room(BaseNode):
    """A room within a building (e.g., kitchen, bedroom, bathroom).

    Typical attributes: ``class_name``, ``size``, ``shape``.
    """

    @property
    def building(self) -> Building | None:
        """Return the parent Building, if any."""
        return self._parent if isinstance(self._parent, Building) else None

    @property
    def objects(self) -> list[Object]:
        """Return all direct child Object nodes in this room."""
        return [c for c in self._children if isinstance(c, Object)]

    @property
    def frontiers(self) -> list[Frontier]:
        """Return all Frontier nodes attached to this room."""
        return [c for c in self._children if isinstance(c, Frontier)]


@dataclass
class Object(BaseNode):
    """A physical object within a room (e.g., table, chair, bed).

    Typical attributes: ``class_name``, ``color``, ``material``,
    ``bounding_box``, ``action_affordance``.
    """

    @property
    def room(self) -> Room | None:
        """Return the parent Room, if any."""
        return self._parent if isinstance(self._parent, Room) else None

    @property
    def parts(self) -> list[ObjectPart]:
        """Return all ObjectPart children."""
        return [c for c in self._children if isinstance(c, ObjectPart)]


@dataclass
class ObjectPart(BaseNode):
    """A sub-component of an object (e.g., table leg, chair seat).

    Typical attributes: ``class_name``, ``material``.
    """

    @property
    def object(self) -> Object | None:
        """Return the parent Object, if any."""
        return self._parent if isinstance(self._parent, Object) else None


@dataclass
class Frontier(BaseNode):
    """A frontier (boundary / unexplored region) associated with a room.

    Frontiers are useful in robotic exploration to mark areas that have not
    yet been fully observed or mapped.
    """

    pass


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

#: Mapping from type strings used in JSON / dicts → node classes.
NODE_TYPE_MAP: dict[str, type[BaseNode]] = {
    "building": Building,
    "room": Room,
    "object": Object,
    "object_part": ObjectPart,
    "frontier": Frontier,
}


def create_node(node_type: str, **kwargs: Any) -> BaseNode:
    """Instantiate a node by its type string.

    Parameters
    ----------
    node_type : str
        One of ``"building"``, ``"room"``, ``"object"``, ``"object_part"``,
        ``"frontier"``.
    **kwargs
        Forwarded to the node constructor (``id``, ``label``, ``attributes``).

    Returns
    -------
    BaseNode
        An instance of the appropriate concrete node class.

    Raises
    ------
    ValueError
        If *node_type* is not recognised.
    """
    cls = NODE_TYPE_MAP.get(node_type.lower())
    if cls is None:
        raise ValueError(
            f"Unknown node type {node_type!r}. "
            f"Expected one of: {list(NODE_TYPE_MAP.keys())}"
        )
    return cls(**kwargs)
