"""Example usage of the scene_graph_3d library.

Run from the project root:
    python main.py
"""

from scene_graph_3d import SceneGraph


def demo_load_from_json() -> None:
    """Demonstrate loading a scene graph from JSON and inspecting it."""
    print("=" * 60)
    print("  3D Scene Graph — JSON Loading Demo")
    print("=" * 60)

    # Load the graph from the example JSON file.
    sg = SceneGraph.load_from_json("data/example_scene.json")

    # 1. High-level overview
    print(f"\n{repr(sg)}")

    # 2. Node counts by type
    print("\nNode counts by type:")
    for node_type, count in sorted(sg.summary().items()):
        print(f"  {node_type:15s} {count}")
    print(f"  {'Total':15s} {sg.num_nodes}")

    # 3. List rooms and their objects
    print("\nRooms and objects:")
    for room in sg.rooms:
        print(f"\n  [{room.id}] {room.label}")
        attrs = room.attributes
        if "size" in attrs:
            print(f"    Size: {attrs['size']}")
        for obj in room.objects:
            parts_info = ""
            if obj.parts:
                part_labels = [p.label for p in obj.parts]
                parts_info = f"  (parts: {', '.join(part_labels)})"
            print(f"    - {obj.label} ({obj.attributes.get('material', '?')}){parts_info}")
        for frontier in room.frontiers:
            print(f"    ~ Frontier: {frontier.label}")

    # 4. Tree view
    print("\nFull tree:")
    print(sg)

    # 5. Query by label
    print("\nSearch for 'bed':")
    results = sg.find_by_label("bed")
    for node in results:
        print(f"  Found: {node} (depth={node.depth})")

    # 6. Direct node lookup
    node = sg.get_node("obj_1")
    if node:
        print(f"\nDirect lookup 'obj_1': {node}")
        print(f"  Parent: {node.parent}")
        print(f"  Attributes: {node.attributes}")


if __name__ == "__main__":
    demo_load_from_json()
