"""Visualization tools for 3D Scene Graphs.

Usage::

    from scene_graph_3d import SceneGraph
    from scene_graph_3d.visualization import export_dot, color_tree_str

    sg = SceneGraph.load_from_json("data/example_scene.json")
    export_dot(sg, "output/scene_graph.png")
    print(color_tree_str(sg))
"""

from __future__ import annotations

from pathlib import Path

from scene_graph_3d.graph import SceneGraph
from scene_graph_3d.nodes import BaseNode, Building, Frontier, Object, ObjectPart, Room

import graphviz as gv

# ---------------------------------------------------------------------------
# Colour — one colour per node type
# ---------------------------------------------------------------------------

NODE_COLORS: dict[type, str] = {
    Building: "#E74C3C",     # red
    Room: "#3498DB",         # blue
    Object: "#2ECC71",       # green
    ObjectPart: "#9B59B6",   # purple
    Frontier: "#F39C12",     # orange
}

NODE_COLORS_LIGHT: dict[type, str] = {
    Building: "#FADBD8",
    Room: "#D6EAF8",
    Object: "#D5F5E3",
    ObjectPart: "#E8DAEF",
    Frontier: "#FDEBD0",
}


# ---------------------------------------------------------------------------
# Graphviz DOT export
# ---------------------------------------------------------------------------


def export_dot(
    scene_graph: SceneGraph,
    output_path: str | Path | None = None,
    render_format: str = "png",
) -> str:
    """Render the scene graph via Graphviz and save as an image.

    Parameters
    ----------
    scene_graph : SceneGraph
    output_path : str or Path, optional
        Save path for the rendered image (e.g. "output/scene_graph.png").
        No ".dot" source file is written.
    render_format : str
        Graphviz output format — "png", "pdf", or "svg".

    Returns
    -------
    str
        The DOT source string.
    """
    lines: list[str] = []
    lines.append("digraph SceneGraph {")
    lines.append("  rankdir=TB;")
    lines.append('  node [shape=box, style="filled", fontname="Helvetica", fontsize=10];')
    lines.append('  edge [color="#BDC3C7"];')
    lines.append("")

    def _add_node(node: BaseNode) -> None:
        fill = NODE_COLORS_LIGHT.get(type(node), "#D5D8DC")
        border = NODE_COLORS.get(type(node), "#95A5A6")

        attrs_preview = ""
        if node.attributes:
            items = list(node.attributes.items())[:3]
            attrs_preview = "\\n" + "\\n".join(
                f"{k}: {str(v)[:20]}" for k, v in items
            )

        label = f"{type(node).__name__}\\n{node.label}{attrs_preview}"
        lines.append(
            f'  "{node.id}" ['
            f'label="{label}", '
            f'fillcolor="{fill}", '
            f'color="{border}", '
            f'penwidth=2'
            f'];'
        )
        for child in node.children:
            lines.append(f'  "{node.id}" -> "{child.id}";')
            _add_node(child)

    _add_node(scene_graph.root)

    lines.append("}")
    dot_source = "\n".join(lines)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
     
            src = gv.Source(dot_source)
            src.render(str(output_path.with_suffix("")), format=render_format, cleanup=True)
        except Exception:
            pass  
    return dot_source


# ---------------------------------------------------------------------------
# Coloured terminal tree
# ---------------------------------------------------------------------------

_ANSI_COLORS: dict[type, str] = {
    Building: "\033[91m",     # red
    Room: "\033[94m",         # blue
    Object: "\033[92m",       # green
    ObjectPart: "\033[95m",   # magenta
    Frontier: "\033[93m",     # yellow
}
_ANSI_RESET = "\033[0m"
_ANSI_DIM = "\033[2m"


def color_tree_str(scene_graph: SceneGraph) -> str:
    """Return a coloured tree string."""
    lines: list[str] = []

    def _walk(node: BaseNode, prefix: str = "", is_last: bool = True) -> None:
        connector = "└── " if is_last else "├── "
        color = _ANSI_COLORS.get(type(node), "")
        type_name = type(node).__name__
        line = f"{prefix}{connector}{color}{type_name}{_ANSI_RESET}: {node.label}"

        if node.attributes:
            items = list(node.attributes.items())[:2]
            attr_str = ", ".join(f"{k}={v}" for k, v in items)
            line += f"  {_ANSI_DIM}({attr_str}){_ANSI_RESET}"

        lines.append(line)

        children = node.children
        new_prefix = prefix + ("    " if is_last else "│   ")
        for i, child in enumerate(children):
            _walk(child, new_prefix, is_last=(i == len(children) - 1))

    _walk(scene_graph.root)
    return "\n".join(lines)