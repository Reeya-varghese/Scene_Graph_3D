# scene-graph-3d
This repository consists of a Python library for constructing  **3D Scene Graphs (3DSG)** from JSON data and images.

## 3D Scene Graph

A 3D Scene Graph is a semantically rich, hierarchical representation of a physical environment. It organizes a scene into multiple layers of abstraction, where each node carries semantic attributes (such as class labels, geometric properties, and spatial relationships) and is connected to other nodes through typed edges.

This representation is widely used in robotics and computer vision to enable structured reasoning about environments. For example, a robot can query the graph to find which objects are in which room, or how rooms relate to each other spatially.

### Hierarchical Structure

A simple iilustration of a scene graph to understand the basics :

                    Building
                       |
                      Room
                     /   \
                Table   Chair
                /   \
              Cup   Book 

In this example:

The Scene is the root node
The Room contains objects
Objects can have sub-parts
Relationships define how entities are connected

Each layer adds a level of detail: the **building** is decomposed into **rooms**, rooms contain **objects**, and objects may have identifiable **parts**. Edges between nodes encode relationships such as containment ("chair is in kitchen"), spatial proximity ("table is next to chair"), or structural composition ("leg is part of table").

### Key References

- Armeni et al., *"3D Scene Graph: A Structure for Unified Semantics, 3D Space, and Camera"*, ICCV 2019
- Hughes et al., *"Hydra: A Real-time Spatial Perception System for 3D Scene Graph Construction and Optimization"*, 2022

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd scene_graph_3d

# Create a virtual environment (Python 3.10)
python3.10 -m venv .venv
source .venv/bin/activate

# Install the package in editable mode
pip install -e .

# For image-based scene graph construction (requires GPU recommended):
pip install -e ".[image]"

# For development tools:
pip install -e ".[dev]"
```

## Quick Start

```python
from SG3D.graph import SceneGraph

# Load a scene graph from a JSON file
sg = SceneGraph.load_from_json("data/example_scene.json")
print(sg)
```

## Project Structure

```
scene_graph_3d/
├── pyproject.toml              # Package configuration and dependencies
├── README.md
├── main.py                     # Usage examples
├── data/                       # Example JSON scene descriptions
├── images/                     # Example images for segmentation
├── src/
│   └── SG3D/
│       ├── __init__.py
│       ├── nodes.py            # Node classes (Building, Room, Object)
│       ├── graph.py            # SceneGraph class
│       └── image_SAM.py.py     # Image → Scene Graph pipeline
└── tests/
    └── ...
```

## License

MIT
