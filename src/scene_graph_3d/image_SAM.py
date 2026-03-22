"""Construct a 3D Scene Graph from a single image using segmentation.

This module provides a pipeline that:

1. Classifies the room type visible in the image.
2. Segments objects belonging to predefined categories using SAM3.
3. Optionally segments object parts for detected objects.
4. Assembles the detections into a :class:`~scene_graph_3d.graph.SceneGraph`.

The pipeline is intentionally configurable — callers can supply their own
category lists, confidence thresholds, and room labels.

Example
-------
::

    from scene_graph_3d.image_pipeline import ImageSceneGraphBuilder

    builder = ImageSceneGraphBuilder()
    sg = builder.build("images/living_room.jpg")
    print(sg)
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from scene_graph_3d.graph import SceneGraph
from scene_graph_3d.nodes import Building, Frontier, Object, ObjectPart, Room

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default category definitions
# ---------------------------------------------------------------------------

#: Objects to look for, grouped by the rooms they commonly appear in.
DEFAULT_OBJECT_CATEGORIES: dict[str, list[str]] = {
    "living room": [
        "couch", "chair", "coffee table", "tv", "bookshelf",
        "lamp", "rug", "potted plant", "vase", "clock",
    ],
    "kitchen": [
        "dining table", "chair", "refrigerator", "microwave",
        "oven", "sink", "bowl", "bottle", "cup",
    ],
    "bedroom": [
        "bed", "desk", "chair", "lamp", "clock",
        "wardrobe", "pillow", "book", "potted plant",
    ],
    "bathroom": [
        "toilet", "sink", "bathtub", "mirror", "towel",
    ],
}

#: Sub-parts to attempt segmenting for specific object classes.
DEFAULT_PART_CATEGORIES: dict[str, list[str]] = {
    "table": ["table top", "table leg"],
    "coffee table": ["table top", "table leg"],
    "dining table": ["table top", "table leg"],
    "chair": ["chair seat", "chair back", "chair leg"],
    "bed": ["mattress", "pillow", "bed frame"],
    "couch": ["seat cushion", "armrest", "backrest"],
    "desk": ["desk top", "desk leg", "drawer"],
    "toilet": ["toilet seat", "toilet lid", "toilet bowl"],
    "sink": ["faucet", "basin", "drain"],
    "bathtub": ["faucet", "drain", "bathtub rim"],
    "refrigerator": ["refrigerator door", "refrigerator handle"],
    "tv": ["tv screen", "tv stand"],
    "bookshelf": ["shelf", "book"],
}

#: Room types the classifier will consider.
DEFAULT_ROOM_TYPES: list[str] = [
    "living room", "kitchen", "bedroom", "bathroom",
    "dining room", "hallway", "office",
]


# ---------------------------------------------------------------------------
# Segmentation result container
# ---------------------------------------------------------------------------


@dataclass
class SegmentationResult:
    """Holds a single segmented region from the image."""

    label: str
    mask: np.ndarray  # (H, W) binary mask
    score: float = 0.0
    bbox: tuple[int, int, int, int] | None = None  # (x_min, y_min, x_max, y_max)

    def compute_bbox(self) -> tuple[int, int, int, int]:
        """Compute the bounding box from the mask if not already set."""
        if self.bbox is not None:
            return self.bbox
        rows = np.any(self.mask, axis=1)
        cols = np.any(self.mask, axis=0)
        y_min, y_max = int(np.argmax(rows)), int(self.mask.shape[0] - np.argmax(rows[::-1]) - 1)
        x_min, x_max = int(np.argmax(cols)), int(self.mask.shape[1] - np.argmax(cols[::-1]) - 1)
        self.bbox = (x_min, y_min, x_max, y_max)
        return self.bbox

    @property
    def area_pixels(self) -> int:
        """Number of pixels in the mask."""
        return int(self.mask.sum())

    @property
    def area_fraction(self) -> float:
        """Fraction of the image covered by this mask."""
        return self.area_pixels / self.mask.size


# ---------------------------------------------------------------------------
# SAM2 segmentation wrapper
# ---------------------------------------------------------------------------


class SAM2Segmenter:
    """Text-prompted segmentation using OWL-v2 (detection) + SAM2 (masks).

    Parameters
    ----------
    sam_model_name : str
        HuggingFace SAM2 model identifier.
    detection_model_name : str
        HuggingFace zero-shot object detection model (OWL-v2).
    device : str or None
        Torch device. Defaults to ``"cuda"`` if available, else ``"cpu"``.
    score_threshold : float
        Minimum detection confidence for keeping a box.
    mask_threshold : float
        Threshold for binarising predicted masks.
    """

    def __init__(
        self,
        sam_model_name: str = "facebook/sam2-hiera-tiny",
        detection_model_name: str = "google/owlv2-base-patch16-ensemble",
        device: str | None = None,
        score_threshold: float = 0.1,
        mask_threshold: float = 0.5,
    ) -> None:
        from transformers import Sam2Model, Sam2Processor, pipeline

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading SAM2 model %s on %s …", sam_model_name, self.device)
        self.sam_processor = Sam2Processor.from_pretrained(sam_model_name)
        self.sam_model = Sam2Model.from_pretrained(sam_model_name).to(self.device)

        logger.info("Loading detection model %s …", detection_model_name)
        self.detector = pipeline(
            "zero-shot-object-detection",
            model=detection_model_name,
            device=self.device,
        )
        self.score_threshold = score_threshold
        self.mask_threshold = mask_threshold

    def segment(
        self,
        image: Image.Image,
        text_prompts: list[str],
    ) -> list[SegmentationResult]:
        """Run segmentation for the given text prompts.

        Uses OWL-v2 to detect bounding boxes, then SAM2 to produce masks.

        Parameters
        ----------
        image : PIL.Image.Image
            The input image.
        text_prompts : list[str]
            Text descriptions of objects to segment.

        Returns
        -------
        list[SegmentationResult]
            One result per detected instance, sorted by mask area descending.
        """
        if not text_prompts:
            return []

        # Step 1: detect boxes from text prompts using OWL-v2.
        raw_detections = self.detector(image, candidate_labels=text_prompts)
        raw_detections = [d for d in raw_detections if d["score"] >= self.score_threshold]
        if not raw_detections:
            return []

        # Step 2: for each box, run SAM2 to get a precise mask.
        detections: list[SegmentationResult] = []
        for det in raw_detections:
            box = det["box"]
            input_boxes = [[[box["xmin"], box["ymin"], box["xmax"], box["ymax"]]]]

            inputs = self.sam_processor(
                images=image,
                input_boxes=input_boxes,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self.sam_model(**inputs)

            # pred_masks shape: (batch=1, num_objects=1, num_mask_candidates, H, W)
            # post_process_masks returns list[Tensor], one per batch item,
            # each of shape (num_objects, num_mask_candidates, H_orig, W_orig).
            orig_sizes = inputs.get("original_sizes", [[image.size[1], image.size[0]]])
            processed_masks = self.sam_processor.post_process_masks(
                outputs.pred_masks,
                orig_sizes,
                mask_threshold=self.mask_threshold,
            )

            # processed_masks[0]: (num_objects, num_candidates, H, W)
            # processed_masks[0][0]: (num_candidates, H, W) — our single box
            obj_masks = processed_masks[0][0]  # (num_candidates, H, W)
            if obj_masks.shape[0] == 0:
                continue

            # SAM2 provides IoU scores per mask candidate; use them to pick best.
            if hasattr(outputs, "iou_scores") and outputs.iou_scores is not None:
                best_idx = int(outputs.iou_scores[0][0].argmax())
            else:
                best_idx = int(obj_masks.float().sum(dim=(-2, -1)).argmax())

            mask_np = obj_masks[best_idx].cpu().numpy().astype(bool)
            result = SegmentationResult(
                label=det["label"],
                mask=mask_np,
                score=float(det["score"]),
            )
            result.compute_bbox()
            detections.append(result)

        detections.sort(key=lambda d: d.area_pixels, reverse=True)
        return detections


# ---------------------------------------------------------------------------
# Pipeline: Image → SceneGraph
# ---------------------------------------------------------------------------


class ImageSceneGraphBuilder:
    """Build a :class:`SceneGraph` from a single image.

    Parameters
    ----------
    segmenter : SAM2Segmenter or None
        A pre-initialised segmenter. If ``None`` one will be created lazily.
    room_types : list[str] or None
        Room labels to classify. Defaults to :data:`DEFAULT_ROOM_TYPES`.
    object_categories : dict[str, list[str]] or None
        Per-room object lists. Defaults to :data:`DEFAULT_OBJECT_CATEGORIES`.
    part_categories : dict[str, list[str]] or None
        Per-object part lists. Defaults to :data:`DEFAULT_PART_CATEGORIES`.
    detect_parts : bool
        Whether to attempt part-level segmentation.
    min_object_area_fraction : float
        Discard objects covering less than this fraction of the image.
    """

    def __init__(
        self,
        segmenter: SAM2Segmenter | None = None,
        room_types: list[str] | None = None,
        object_categories: dict[str, list[str]] | None = None,
        part_categories: dict[str, list[str]] | None = None,
        detect_parts: bool = True,
        min_object_area_fraction: float = 0.001,
    ) -> None:
        self._segmenter = segmenter
        self.room_types = room_types or DEFAULT_ROOM_TYPES
        self.object_categories = object_categories or DEFAULT_OBJECT_CATEGORIES
        self.part_categories = part_categories or DEFAULT_PART_CATEGORIES
        self.detect_parts = detect_parts
        self.min_object_area_fraction = min_object_area_fraction

    @property
    def segmenter(self) -> SAM2Segmenter:
        """Lazily initialise the segmenter on first access."""
        if self._segmenter is None:
            self._segmenter = SAM2Segmenter()
        return self._segmenter

    # -- Public API ----------------------------------------------------------

    def build(
        self,
        image_path: str | Path,
        building_label: str = "Building (from image)",
    ) -> SceneGraph:
        """Construct a scene graph from an image file.

        Parameters
        ----------
        image_path : str or Path
            Path to an indoor scene image.
        building_label : str
            Label for the root building node.

        Returns
        -------
        SceneGraph
        """
        image_path = Path(image_path)
        image = Image.open(image_path).convert("RGB")
        logger.info("Loaded image %s (%dx%d)", image_path.name, *image.size)

        # Step 1 — Classify room type.
        room_label = self._classify_room(image)
        logger.info("Detected room type: %s", room_label)

        # Step 2 — Segment objects for this room type.
        object_prompts = self._get_object_prompts(room_label)
        object_detections = self.segmenter.segment(image, object_prompts)
        object_detections = self._filter_detections(object_detections)
        logger.info("Detected %d objects", len(object_detections))

        # Step 3 — Optionally segment parts for each detected object.
        parts_map: dict[str, list[SegmentationResult]] = {}
        if self.detect_parts:
            parts_map = self._detect_parts_for_objects(image, object_detections)

        # Step 4 — Assemble the SceneGraph.
        return self._assemble_graph(
            building_label=building_label,
            room_label=room_label,
            object_detections=object_detections,
            parts_map=parts_map,
            image_size=image.size,
        )

    # -- Internal steps ------------------------------------------------------

    def _classify_room(self, image: Image.Image) -> str:
        """Determine the room type by segmenting room-level prompts.

        The room type whose prompt yields the largest mask area wins.
        """
        results = self.segmenter.segment(image, self.room_types)
        if not results:
            logger.warning("Could not classify room type — defaulting to 'room'.")
            return "room"
        # Largest mask area → most likely room type.
        best = max(results, key=lambda r: r.area_pixels)
        return best.label

    def _get_object_prompts(self, room_label: str) -> list[str]:
        """Return object categories relevant to *room_label*."""
        # Try exact match first, then fall back to all categories.
        prompts = self.object_categories.get(room_label)
        if prompts:
            return prompts
        # Combine all categories as a fallback.
        seen: set[str] = set()
        all_prompts: list[str] = []
        for cats in self.object_categories.values():
            for c in cats:
                if c not in seen:
                    seen.add(c)
                    all_prompts.append(c)
        return all_prompts

    def _filter_detections(
        self, detections: list[SegmentationResult]
    ) -> list[SegmentationResult]:
        """Remove detections that are too small and deduplicate overlaps.

        Applies mask-based Non-Maximum Suppression: for detections with the
        same label, if two masks overlap by more than 50% (IoU), the lower-
        scoring one is dropped.
        """
        # 1. Remove tiny detections.
        filtered = [d for d in detections if d.area_fraction >= self.min_object_area_fraction]

        # 2. Mask-based NMS per label to remove duplicate detections.
        # Detections are already sorted by area descending from the segmenter.
        kept: list[SegmentationResult] = []
        for det in filtered:
            is_duplicate = False
            for existing in kept:
                if existing.label != det.label:
                    continue
                # Compute IoU between masks.
                intersection = np.logical_and(existing.mask, det.mask).sum()
                union = np.logical_or(existing.mask, det.mask).sum()
                if union > 0 and (intersection / union) > 0.5:
                    is_duplicate = True
                    break
            if not is_duplicate:
                kept.append(det)

        return kept

    def _detect_parts_for_objects(
        self,
        image: Image.Image,
        object_detections: list[SegmentationResult],
    ) -> dict[str, list[SegmentationResult]]:
        """For each detected object, try segmenting sub-parts."""
        parts_map: dict[str, list[SegmentationResult]] = {}

        for det in object_detections:
            part_prompts = self.part_categories.get(det.label, [])
            if not part_prompts:
                continue

            part_results = self.segmenter.segment(image, part_prompts)
            part_results = self._filter_detections(part_results)

            # Keep only parts whose mask overlaps significantly with the object.
            relevant_parts: list[SegmentationResult] = []
            for part in part_results:
                overlap = np.logical_and(det.mask, part.mask).sum()
                part_area = part.mask.sum()
                if part_area > 0 and (overlap / part_area) > 0.3:
                    relevant_parts.append(part)

            if relevant_parts:
                # Use a unique key per detection.
                key = f"{det.label}_{id(det)}"
                parts_map[key] = relevant_parts

        return parts_map

    # -- Graph assembly ------------------------------------------------------

    @staticmethod
    def _make_id(prefix: str) -> str:
        """Generate a short unique id."""
        return f"{prefix}_{uuid.uuid4().hex[:8]}"

    @staticmethod
    def _bbox_to_attrs(
        det: SegmentationResult,
        image_size: tuple[int, int],
    ) -> dict[str, Any]:
        """Convert a detection into node attributes."""
        w, h = image_size
        bbox = det.compute_bbox()
        return {
            "class_name": det.label,
            "score": round(det.score, 4),
            "bbox_pixels": list(bbox),
            "bbox_normalised": [
                round(bbox[0] / w, 4),
                round(bbox[1] / h, 4),
                round(bbox[2] / w, 4),
                round(bbox[3] / h, 4),
            ],
            "area_fraction": round(det.area_fraction, 6),
        }

    def _assemble_graph(
        self,
        building_label: str,
        room_label: str,
        object_detections: list[SegmentationResult],
        parts_map: dict[str, list[SegmentationResult]],
        image_size: tuple[int, int],
    ) -> SceneGraph:
        """Stitch detections into a SceneGraph."""
        # Root
        building = Building(
            id=self._make_id("building"),
            label=building_label,
            attributes={"source": "image"},
        )

        # Room
        room = Room(
            id=self._make_id("room"),
            label=room_label.title(),
            attributes={"class_name": room_label},
        )
        building.add_child(room)

        # Objects (and their parts)
        for det in object_detections:
            obj_node = Object(
                id=self._make_id("obj"),
                label=det.label.title(),
                attributes=self._bbox_to_attrs(det, image_size),
            )
            room.add_child(obj_node)

            # Attach parts if available.
            det_key = f"{det.label}_{id(det)}"
            for part_det in parts_map.get(det_key, []):
                part_node = ObjectPart(
                    id=self._make_id("part"),
                    label=part_det.label.title(),
                    attributes=self._bbox_to_attrs(part_det, image_size),
                )
                obj_node.add_child(part_node)

        return SceneGraph(building)


# ---------------------------------------------------------------------------
# Overlay visualisation helper (from the exercise spec)
# ---------------------------------------------------------------------------


def overlay_masks(
    image: Image.Image,
    masks: list[np.ndarray] | np.ndarray | torch.Tensor,
    labels: list[str] | None = None,
) -> Image.Image:
    """Draw coloured semi-transparent masks on top of *image*.

    Parameters
    ----------
    image : PIL.Image.Image
        The original image.
    masks : array-like
        Binary masks of shape ``(N, H, W)``.
    labels : list[str] or None
        Optional labels (not drawn on the image but can be used externally).

    Returns
    -------
    PIL.Image.Image
        The composited RGBA image.
    """
    import matplotlib

    image = image.convert("RGBA")

    if isinstance(masks, torch.Tensor):
        masks_np = masks.cpu().numpy()
    elif isinstance(masks, list):
        masks_np = np.stack(masks)
    else:
        masks_np = masks

    masks_uint8 = (255 * masks_np.astype(np.uint8))
    n_masks = masks_uint8.shape[0]
    cmap = matplotlib.colormaps.get_cmap("rainbow").resampled(max(n_masks, 1))

    for i in range(n_masks):
        color = tuple(int(c * 255) for c in cmap(i)[:3])
        mask_img = Image.fromarray(masks_uint8[i])
        overlay = Image.new("RGBA", image.size, color + (0,))
        alpha = mask_img.point(lambda v: int(v * 0.5))
        overlay.putalpha(alpha)
        image = Image.alpha_composite(image, overlay)

    return image