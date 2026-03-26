# scene-graph-3d

A Python package for constructing **3D Scene Graphs (3DSG)** from JSON data or images.

## What is a 3D Scene Graph?

A 3D Scene Graph is a hierarchical, semantically rich representation of a physical environment used in robotics and computer vision. Nodes carry semantic attributes (labels, geometry, material) and edges encode containment and spatial relationships.

```
Building
└── Room
    ├── Object  (e.g. Table)
    │   ├── ObjectPart  (e.g. Table Top)
    │   └── ObjectPart  (e.g. Table Leg)
    └── Frontier  (unexplored region)
```

![Example scene graph](output/scene_graph_json.png)

---

## How It Works

The package has two ways to build a `SceneGraph`, and one way to visualise it.

**From JSON** — `graph.py` parses a nested dictionary (loaded from a `.json` file) and recursively constructs typed nodes (`Building -> Room -> Object -> ObjectPart`). All nodes are indexed in a flat lookup table for fast queries by id or label.

**From an image** — `image_SAM.py` runs a three-step pipeline:
1. **Room classification** — OWL-v2 zero-shot detection identifies the room type (living room, kitchen, etc.) by finding which prompt produces the largest mask.
2. **Object segmentation** — OWL-v2 detects bounding boxes for room-specific object categories; SAM2 refines each box into a precise pixel mask. Overlapping duplicates are removed with mask-based NMS.
3. **Part segmentation** — for each detected object, sub-part prompts (e.g. "chair seat", "table leg") are run against the object's mask region.

> **Note:** The image pipeline downloads and loads two large models (OWL-v2 and SAM2) on first use. Expect a slow cold start; a GPU is recommended.

**Visualization** — `visualization.py` generates a Graphviz DOT description of the graph and renders it to PNG. A separate `color_tree_str` function prints an ANSI-coloured tree to the terminal.

---

## Installation

```bash
git clone <repo-url>
cd Scene_Graph_3D

python3.10 -m venv .venv
source .venv/bin/activate

# Core package
pip install -e .


```

---

## Quick Start

### From JSON

```python
from scene_graph_3d import SceneGraph

sg = SceneGraph.load_from_json("data/example_scene.json")
print(sg)           # tree view
print(repr(sg))     # summary
```

### From an Image

```python
from scene_graph_3d.image_SAM import ImageSceneGraphBuilder

builder = ImageSceneGraphBuilder(detect_parts=True)
sg = builder.build("images/living_room.jpg")
print(sg)
```

### Visualization

```python
from scene_graph_3d.visualization import export_dot, color_tree_str

export_dot(sg, "output/scene_graph.png")   # saves PNG via Graphviz
print(color_tree_str(sg))                  # coloured terminal tree
```

---

## Running the Application

`main.py` is the application entry point.

```bash
# JSON demo (default — loads data/example_scene.json)
python main.py

# Image pipeline
python main.py --image images/living_room.jpg

# Coloured terminal tree
python main.py --visualize

# Combine flags
python main.py --image images/living_room.jpg --visualize --output-dir output

# Skip JSON demo
python main.py --image images/living_room.jpg --skip-json
```

Outputs (PNGs) are written to `--output-dir` (default: `output/`).

---

## Project Structure

```
Scene_Graph_3D/
├── pyproject.toml              # package config and dependencies
├── README.md
├── main.py                     # CLI application
├── data/                       # example JSON scene descriptions
├── images/                     # example images
├── output/                     # generated outputs (PNGs, overlays)
├── src/
│   └── scene_graph_3d/
│       ├── __init__.py
│       ├── nodes.py            # node classes: Building, Room, Object, ObjectPart, Frontier
│       ├── graph.py            # SceneGraph container and query API
│       ├── image_SAM.py        # image -> SceneGraph pipeline (OWL-v2 + SAM2)
│       └── visualization.py    # Graphviz PNG export and terminal tree
└── tests/
```
