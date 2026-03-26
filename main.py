"""3D Scene Graph — application entry point.

Run from the project root:
    python main.py [--image <path>] [--skip-json] [--visualize] [--output-dir <dir>]
"""

from scene_graph_3d import SceneGraph
from scene_graph_3d.image_SAM import ImageSceneGraphBuilder, overlay_masks
from scene_graph_3d.visualization import export_dot, color_tree_str
from PIL import Image
import argparse
from pathlib import Path


def demo_load_from_json(output_dir: str = "output") -> None:
    """Load a scene graph from JSON, inspect it, and save a PNG."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("-" * 60)
    print("  3D Scene Graph — JSON")
    print("-" * 60)

    sg = SceneGraph.load_from_json("data/example_scene.json")

    print(f"\n{repr(sg)}")
    print("\nFull tree:")
    print(sg)

    print("\nNode counts by type:")
    for node_type, count in sorted(sg.summary().items()):
        print(f"  {node_type:15s} {count}")
    print(f"  {'Total':15s} {sg.num_nodes}")

    print("\nRooms and objects:")
    for room in sg.rooms:
        print(f"\n  [{room.id}] {room.label}")
        if "size" in room.attributes:
            print(f"    Size: {room.attributes['size']}")
        for obj in room.objects:
            parts_info = ""
            if obj.parts:
                parts_info = f"  (parts: {', '.join(p.label for p in obj.parts)})"
            print(f"    - {obj.label} ({obj.attributes.get('material', '?')}){parts_info}")
        for frontier in room.frontiers:
            print(f"    ~ Frontier: {frontier.label}")

    print("\nSearch for 'bed':")
    for node in sg.find_by_label("bed"):
        print(f"  Found: {node} (depth={node.depth})")

    node = sg.get_node("obj_2")
    if node:
        print(f"\nDirect lookup 'obj_2': {node}")
        print(f"  Parent: {node.parent}")
        print(f"  Attributes: {node.attributes}")

    png_path = out / "scene_graph_json.png"
    export_dot(sg, output_path=png_path)
    print(f"\nScene graph PNG saved to: {png_path}")


def demo_image_pipeline(image_path: str, output_dir: str = "output") -> None:
    """Build a scene graph from an image via SAM2 + OWL-v2."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("-" * 60)
    print("  3D Scene Graph — Image")
    print("-" * 60)
    print(f"\nInput image: {image_path}")

    builder = ImageSceneGraphBuilder(detect_parts=True)
    sg = builder.build(image_path)

    print(f"\n{repr(sg)}")
    print("\nNode counts by type:")
    for node_type, count in sorted(sg.summary().items()):
        print(f"  {node_type:15s} {count}")

    print("\nDetected scene structure:")
    print(sg)

    print("\nObject details:")
    for obj in sg.objects:
        attrs = obj.attributes
        print(f"\n  {obj.label} (score={attrs.get('score', '?')})")
        if "bbox_normalised" in attrs:
            print(f"    Bounding box (normalised): {attrs['bbox_normalised']}")
        if "area_fraction" in attrs:
            print(f"    Image coverage: {attrs['area_fraction'] * 100:.2f}%")
        for part in obj.parts:
            print(f"    └── {part.label} (score={part.attributes.get('score', '?')})")

    # Save segmentation overlay.
    masks = [obj.attributes["segmentation_mask"] for obj in sg.objects if "segmentation_mask" in obj.attributes]
    labels = [obj.label for obj in sg.objects if "segmentation_mask" in obj.attributes]
    if masks:
        overlay = overlay_masks(Image.open(image_path).convert("RGB"), masks, labels)
        overlay_path = out / (Path(image_path).stem + "_overlay.png")
        overlay.save(str(overlay_path))
        print(f"\nOverlay saved to: {overlay_path}")

    png_path = out / "scene_graph.png"
    export_dot(sg, output_path=png_path)
    print(f"Scene graph PNG saved to: {png_path}")


def demo_visualization(sg: SceneGraph) -> None:
    """Print a coloured terminal tree for the given scene graph."""
    print("\n" + "-" * 60)
    print("  3D Scene Graph — Visualization")
    print("-" * 60)
    print("\nColoured tree view:")
    print(color_tree_str(sg))


def main() -> None:
    parser = argparse.ArgumentParser(description="3D Scene Graph")
    parser.add_argument("--image", type=str, default=None, help="Path to an indoor scene image.")
    parser.add_argument("--skip-json", action="store_true", help="Skip the JSON loading demo.")
    parser.add_argument("--visualize", action="store_true", help="Print a coloured terminal tree.")
    parser.add_argument("--output-dir", type=str, default="output", help="Output directory (default: output).")
    args = parser.parse_args()

    sg = None

    if not args.skip_json:
        demo_load_from_json(output_dir=args.output_dir)
        sg = SceneGraph.load_from_json("data/example_scene.json")

    if args.image:
        demo_image_pipeline(args.image, output_dir=args.output_dir)

    if args.visualize:
        if sg is None:
            sg = SceneGraph.load_from_json("data/example_scene.json")
        demo_visualization(sg)

    if not args.skip_json and not args.image and not args.visualize:
        print("\n" + "-" * 60)
        print("  Run with --image <path.jpg> to try the image pipeline.")
        print("  Run with --visualize to print a coloured terminal tree.")
        print("-" * 60)


if __name__ == "__main__":
    main()
