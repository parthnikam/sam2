#!/usr/bin/env python3
"""Click-select objects in an MP4 or image folder using SAM 2.

Video:
    - Saves an overlaid MP4 in a <video>_videos folder.
    - Saves binary masks for every frame in a <video>_masks folder.

Image folder:
    - Selects objects on the initial image.
    - Propagates masks through the image sequence.
    - Saves binary masks with original filenames in a masked folder.

Prompts the user to label objects again if a frame has no mask or a very small
mask area, then continues propagation from that frame.
"""

import argparse
import contextlib
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

from sam2.build_sam import build_sam2_video_predictor


MODEL_CONFIGS = {
    "tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "large": "configs/sam2.1/sam2.1_hiera_l.yaml",
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}

COLORS = [
    (40, 220, 255),
    (255, 120, 50),
    (100, 230, 90),
    (220, 80, 220),
    (40, 150, 255),
    (255, 220, 70),
    (200, 200, 200),
    (80, 230, 200),
]


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def inference_context(device: torch.device):
    if device.type == "cuda":
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
        return torch.autocast("cuda", dtype=dtype)

    return contextlib.nullcontext()


def color_for(obj_id: int) -> Tuple[int, int, int]:
    return COLORS[(obj_id - 1) % len(COLORS)]


def overlay_masks(
    frame: np.ndarray,
    masks: Dict[int, np.ndarray],
    alpha: float = 0.48,
) -> np.ndarray:

    result = frame.copy()

    for obj_id, mask in masks.items():

        if mask.shape[:2] != frame.shape[:2]:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (frame.shape[1], frame.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        color = np.asarray(
            color_for(obj_id),
            dtype=np.float32,
        )

        pixels = mask.astype(bool)

        result[pixels] = (
            result[pixels].astype(np.float32) * (1.0 - alpha)
            + color * alpha
        ).astype(np.uint8)

    return result


def masks_from_output(object_ids, mask_logits):

    masks = {}

    for index, obj_id in enumerate(object_ids):

        mask = (
            mask_logits[index]
            .squeeze()
            .detach()
            .float()
            .cpu()
            .numpy()
            > 0.0
        )

        masks[int(obj_id)] = mask

    return masks


def mask_from_logits(
    mask_logits,
    width: int,
    height: int,
) -> np.ndarray:
    """Convert SAM 2 mask logits into a combined binary uint8 mask."""
    if mask_logits.numel() == 0 or mask_logits.shape[0] == 0:
        return np.zeros((height, width), dtype=np.uint8)

    foreground = (mask_logits[:, 0] > 0).any(dim=0)
    mask = (
        foreground
        .to(torch.uint8)
        .mul(255)
        .cpu()
        .numpy()
    )

    if mask.shape != (height, width):
        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

    return mask


def save_binary_mask(mask: np.ndarray, output_path: Path):
    """Write a single-channel uint8 binary mask image to disk."""
    if not cv2.imwrite(str(output_path), mask):
        raise RuntimeError(f"Could not write mask: {output_path}")


def check_mask_prompt_reason(
    mask: np.ndarray,
    min_mask_ratio: float,
) -> Optional[str]:
    """Return a prompt reason if a frame has no mask or a very small mask area."""
    foreground_pixels = int(np.count_nonzero(mask))
    if foreground_pixels == 0:
        return "No mask detected (0 px)"

    total_pixels = mask.size
    if min_mask_ratio > 0 and total_pixels > 0:
        mask_ratio = foreground_pixels / total_pixels
        if mask_ratio < min_mask_ratio:
            return (
                f"Small mask ({foreground_pixels} px, "
                f"{mask_ratio:.3%} < {min_mask_ratio:.3%})"
            )

    return None


def log_progress(
    processed: int,
    total_frames: int,
    device: torch.device,
    unit: str,
):
    """Log frame processing progress and CUDA memory stats periodically."""
    if processed % 25 == 0 or (total_frames and processed == total_frames):
        print(
            f"Processed {processed}/{total_frames or '?'} {unit}",
            flush=True,
        )
        if device.type == "cuda":
            print(
                f"[Memory] CUDA allocated: {torch.cuda.memory_allocated(device) / (1024**2):.2f} MB",
                flush=True,
            )
            print(
                f"[Memory] CUDA reserved: {torch.cuda.memory_reserved(device) / (1024**2):.2f} MB",
                flush=True,
            )


def add_instructions(
    frame,
    selected_obj: int,
    frame_idx: int = 0,
    total_frames: int = 0,
    prompt_reason: str = "",
    is_initial: bool = True,
    num_refs: int = 0,
    has_slider: bool = False,
):

    view = frame.copy()
    total_label = str(total_frames) if total_frames > 0 else "?"
    header = f"Frame {frame_idx + 1}/{total_label}"
    if num_refs > 0:
        header = f"{header} | Refs: {num_refs}"
    if prompt_reason:
        header = f"{header} | {prompt_reason}"

    if is_initial and has_slider:
        controls = "Slider/a/d: frame  n: new obj  1-8: select  q/Esc/Enter: run"
    elif is_initial:
        controls = "n: new obj  1-8: select  s: skip frame  q/Esc: continue"
    else:
        controls = "n: new obj  1-8: select  s: skip  c: auto-run rest  q/Esc: continue"

    lines = [
        header,
        f"Object: {selected_obj} | left: include | right: exclude",
        controls,
    ]

    for row, line in enumerate(lines):

        cv2.putText(
            view,
            line,
            (12, 26 + row * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )

        cv2.putText(
            view,
            line,
            (12, 26 + row * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return view


def select_objects(
    frame,
    predictor,
    state,
    device,
    frame_idx: int = 0,
    total_frames: int = 0,
    initial_masks: Optional[Dict[int, np.ndarray]] = None,
    prompt_reason: str = "",
    selected_obj: int = 1,
    next_obj: int = 1,
    is_initial: bool = True,
    read_frame=None,
    labeled_frames: Optional[set] = None,
) -> Tuple[str, int, bool]:
    """Prompt the user to add point labels on one or more frames.

    When ``read_frame`` is provided and ``total_frames > 1``, a slider allows
    scrubbing through any frame to mark multiple reference frames.

    Returns (action, next_obj, disable_prompts), where action is one of
    'labeled', 'skip', or 'quit'.
    """
    current_idx = frame_idx
    current_frame = frame
    height, width = current_frame.shape[:2]

    scale = min(
        1.0,
        1440 / width,
        900 / height,
    )

    view_width = max(1, round(width * scale))
    view_height = max(1, round(height * scale))

    window = "SAM 2 object selection"

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, view_width, view_height)

    masks_by_frame: Dict[int, Dict[int, np.ndarray]] = {}
    if initial_masks:
        masks_by_frame[current_idx] = dict(initial_masks)
    points_by_frame: Dict[int, list] = {}
    has_slider = read_frame is not None and total_frames > 1

    def redraw():

        canvas = cv2.resize(
            current_frame,
            (view_width, view_height),
        )

        canvas = overlay_masks(canvas, masks_by_frame.get(current_idx, {}))

        fh, fw = current_frame.shape[:2]
        sx = view_width / fw
        sy = view_height / fh

        for obj_id, x, y, label in points_by_frame.get(current_idx, []):

            px = round(x * sx)
            py = round(y * sy)

            color = (
                color_for(obj_id)
                if label == 1
                else (40, 40, 255)
            )

            cv2.circle(
                canvas,
                (px, py),
                7,
                color,
                -1,
                cv2.LINE_AA,
            )

            cv2.circle(
                canvas,
                (px, py),
                9,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.imshow(
            window,
            add_instructions(
                canvas,
                selected_obj,
                frame_idx=current_idx,
                total_frames=total_frames,
                prompt_reason=prompt_reason,
                is_initial=is_initial,
                num_refs=len(points_by_frame),
                has_slider=has_slider,
            ),
        )

    def set_frame(new_idx: int):
        nonlocal current_idx, current_frame
        if (
            read_frame is None
            or new_idx == current_idx
            or new_idx < 0
            or (total_frames > 0 and new_idx >= total_frames)
        ):
            return
        new_frame = read_frame(new_idx)
        if new_frame is None:
            return
        current_idx = new_idx
        current_frame = new_frame
        redraw()

    def on_trackbar(pos: int):
        set_frame(pos)

    if has_slider:
        cv2.createTrackbar("Frame", window, current_idx, total_frames - 1, on_trackbar)

    def on_mouse(event, x, y, _flags, _userdata):

        if event not in (
            cv2.EVENT_LBUTTONDOWN,
            cv2.EVENT_RBUTTONDOWN,
        ):
            return

        fh, fw = current_frame.shape[:2]

        image_x = min(
            fw - 1,
            max(0, round(x * fw / view_width)),
        )

        image_y = min(
            fh - 1,
            max(0, round(y * fh / view_height)),
        )

        label = (
            1 if event == cv2.EVENT_LBUTTONDOWN else 0
        )

        point = np.asarray(
            [[image_x, image_y]],
            dtype=np.float32,
        )

        labels = np.asarray(
            [label],
            dtype=np.int32,
        )

        with torch.inference_mode(), inference_context(device):

            _, object_ids, mask_logits = (
                predictor.add_new_points_or_box(
                    inference_state=state,
                    frame_idx=current_idx,
                    obj_id=selected_obj,
                    points=point,
                    labels=labels,
                    clear_old_points=False,
                )
            )

        masks_by_frame[current_idx] = masks_from_output(
            object_ids,
            mask_logits,
        )

        points_by_frame.setdefault(current_idx, []).append(
            (selected_obj, image_x, image_y, label)
        )
        if labeled_frames is not None:
            labeled_frames.add(current_idx)

        redraw()

    cv2.setMouseCallback(window, on_mouse)

    redraw()

    print(
        f"Frame {current_idx + 1}/{total_frames or '?'}: "
        f"{prompt_reason or 'Select objects using mouse clicks.'}"
    )
    print("Left click = include | Right click = exclude")
    print("Press n for another object, 1-8 to switch object.")
    if is_initial and has_slider:
        print("Use the Frame slider (or a/d) to browse any frame and mark multiple reference frames.")
        print("Press q, Esc, or Enter to start segmentation (or quit if no points were clicked).")
    elif is_initial:
        print("Press s to skip empty frame, q or Esc to start/quit.")
    else:
        print("Press s to keep current mask & skip, c to run remaining frames without prompting, q or Esc to continue.")

    action = "skip"
    disable_prompts = False

    while True:

        key = cv2.waitKey(30) & 0xFF

        if key in (ord("q"), 27) or (has_slider and is_initial and key in (10, 13)):
            if points_by_frame:
                action = "labeled"
            else:
                action = "quit" if is_initial else "skip"
            break

        if has_slider:
            if key in (ord("a"), ord(",")):
                cv2.setTrackbarPos("Frame", window, max(0, current_idx - 1))
            elif key in (ord("d"), ord("."), ord("s")):
                cv2.setTrackbarPos("Frame", window, min(total_frames - 1, current_idx + 1))
        elif key == ord("s") and not points_by_frame:
            action = "skip"
            break

        if key == ord("c") and not is_initial:
            disable_prompts = True
            action = "labeled" if points_by_frame else "skip"
            break

        if key == ord("n"):

            next_obj += 1
            selected_obj = next_obj
            redraw()

        elif ord("1") <= key <= ord("8"):

            selected_obj = key - ord("0")
            next_obj = max(next_obj, selected_obj)
            redraw()

        try:

            if cv2.getWindowProperty(
                window,
                cv2.WND_PROP_VISIBLE,
            ) < 1:
                if points_by_frame:
                    action = "labeled"
                else:
                    action = "quit" if is_initial else "skip"
                break

        except cv2.error:
            if points_by_frame:
                action = "labeled"
            else:
                action = "quit" if is_initial else "skip"
            break

    cv2.destroyAllWindows()

    return action, next_obj, disable_prompts


def select_initial_frame(
    read_frame,
    total_frames: int,
    predictor,
    state,
    device,
) -> Optional[Tuple[int, int, set]]:
    """Allow scrubbing through frames to mark one or more reference frames."""
    frame = read_frame(0)
    if frame is None:
        raise RuntimeError("Could not read first frame.")

    labeled_frames = set()
    action, next_obj_id, _ = select_objects(
        frame,
        predictor,
        state,
        device,
        frame_idx=0,
        total_frames=total_frames,
        prompt_reason="Browse & click reference frames",
        is_initial=True,
        read_frame=read_frame,
        labeled_frames=labeled_frames,
    )
    if action == "labeled" and labeled_frames:
        return min(labeled_frames), next_obj_id, labeled_frames
    return None


def maybe_prompt_frame(
    frame,
    frame_idx: int,
    total_frames: int,
    binary_mask: np.ndarray,
    object_ids,
    object_masks: Dict[int, np.ndarray],
    predictor,
    state,
    device,
    min_mask_ratio: float,
    handled_frames: set,
    prompt_enabled: bool,
    next_obj_id: int,
) -> Tuple[bool, int, bool]:
    """Prompt human to label a frame if its mask is empty or too small.

    Returns (should_repropagate, next_obj_id, prompt_enabled).
    """
    if not prompt_enabled or frame_idx in handled_frames:
        return False, next_obj_id, prompt_enabled

    reason = check_mask_prompt_reason(binary_mask, min_mask_ratio)
    if reason is None:
        return False, next_obj_id, prompt_enabled

    existing_ids = [int(oid) for oid in object_ids]
    default_obj = existing_ids[0] if existing_ids else 1
    max_obj = max(existing_ids + [next_obj_id]) if existing_ids else next_obj_id

    action, next_obj_id, disable_prompts = select_objects(
        frame,
        predictor,
        state,
        device,
        frame_idx=frame_idx,
        total_frames=total_frames,
        initial_masks=object_masks,
        prompt_reason=reason,
        selected_obj=default_obj,
        next_obj=max_obj,
        is_initial=False,
    )

    handled_frames.add(frame_idx)
    if disable_prompts:
        prompt_enabled = False

    return action == "labeled", next_obj_id, prompt_enabled


def load_image_folder(folder: Path, skip: int = 0):
    """Return sorted image paths in ``folder``, optionally skipping frames."""
    if skip < 0:
        raise ValueError(f"skip must be >= 0, got {skip}")

    images = sorted(
        [
            path
            for path in folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda p: p.name.lower(),
    )

    if not images:
        raise RuntimeError(
            f"No supported images found in {folder}"
        )

    if skip > 0:
        images = images[:: skip + 1]

    return images


def propagate_reverse_prefix(
    predictor,
    state,
    device,
    initial_frame_idx: int,
    width: int,
    height: int,
) -> Dict[int, Tuple[np.ndarray, Dict[int, np.ndarray]]]:
    """Propagate backwards from ``initial_frame_idx`` to cover frames ``0 .. initial_frame_idx - 1``."""
    reverse_results: Dict[int, Tuple[np.ndarray, Dict[int, np.ndarray]]] = {}
    if initial_frame_idx <= 0:
        return reverse_results

    with torch.inference_mode(), inference_context(device):
        for frame_idx, object_ids, mask_logits in (
            predictor.propagate_in_video(
                state,
                start_frame_idx=initial_frame_idx,
                reverse=True,
            )
        ):
            if frame_idx >= initial_frame_idx:
                continue
            reverse_results[frame_idx] = (
                mask_from_logits(mask_logits, width, height),
                masks_from_output(object_ids, mask_logits),
            )

    return reverse_results


def process_image_folder(
    folder: Path,
    predictor,
    device,
    output_dir: Path = None,
    min_mask_ratio: float = 0.001,
    skip: int = 0,
):

    import tempfile

    image_paths = load_image_folder(folder, skip=skip)

    output_dir = output_dir or folder / "masked"
    video_output_dir = folder.parent
    mask_video_output = video_output_dir / "masks.mp4"
    overlay_video_output = video_output_dir / "masked_overlay.mp4"

    with tempfile.TemporaryDirectory(
        prefix="sam2_images_"
    ) as temp_name:

        temp_dir = Path(temp_name)

        for index, image_path in enumerate(image_paths):

            frame = cv2.imread(str(image_path))

            if frame is None:
                raise RuntimeError(
                    f"Could not read image: {image_path}"
                )

            temp_path = temp_dir / f"{index:06d}.jpg"

            if not cv2.imwrite(str(temp_path), frame):
                raise RuntimeError(
                    f"Could not prepare image: {image_path}"
                )

        if skip > 0:
            print(
                f"Loaded {len(image_paths)} images "
                f"(skipping {skip} frame(s) between kept frames)."
            )
        else:
            print(f"Loaded {len(image_paths)} images.")

        with torch.inference_mode(), inference_context(device):
            state = predictor.init_state(
                video_path=str(temp_dir)
            )

        total_frames = len(image_paths)
        first_frame = cv2.imread(str(image_paths[0]))
        if first_frame is None:
            raise RuntimeError(f"Could not read image: {image_paths[0]}")
        height, width = first_frame.shape[:2]

        def read_image_frame(idx: int):
            if idx < 0 or idx >= total_frames:
                return None
            if idx == 0:
                return first_frame
            frame = cv2.imread(str(image_paths[idx]))
            if frame is None:
                raise RuntimeError(f"Could not read image: {image_paths[idx]}")
            return frame

        initial = select_initial_frame(
            read_image_frame,
            total_frames,
            predictor,
            state,
            device,
        )
        if initial is None:
            print("No points selected. Nothing saved.")
            predictor.reset_state(state)
            return
        initial_frame_idx, next_obj_id, labeled_frames = initial

        print("Propagating masks across images...")

        output_dir.mkdir(parents=True, exist_ok=True)

        # Create MP4 writer.
        fps = 30.0

        mask_writer = cv2.VideoWriter(
            str(mask_video_output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
            isColor=True,
        )

        overlay_writer = cv2.VideoWriter(
            str(overlay_video_output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
            isColor=True,
        )

        if not mask_writer.isOpened() or not overlay_writer.isOpened():
            mask_writer.release()
            overlay_writer.release()
            raise RuntimeError(
                "Could not create output videos: "
                f"{mask_video_output} and {overlay_video_output}"
            )

        processed = 0

        try:

            reverse_results = propagate_reverse_prefix(
                predictor,
                state,
                device,
                initial_frame_idx,
                width,
                height,
            )

            blank_mask = np.zeros((height, width), dtype=np.uint8)
            for idx in range(initial_frame_idx):
                original_path = image_paths[idx]
                original_frame = cv2.imread(str(original_path))
                if original_frame is None:
                    raise RuntimeError(f"Could not read image: {original_path}")
                mask, object_masks = reverse_results.pop(idx, (blank_mask, {}))
                save_binary_mask(mask, output_dir / original_path.name)
                mask_writer.write(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
                overlay_frame = overlay_masks(original_frame, object_masks)
                if overlay_frame.shape[:2] != (height, width):
                    overlay_frame = cv2.resize(
                        overlay_frame,
                        (width, height),
                        interpolation=cv2.INTER_LINEAR,
                    )
                overlay_writer.write(overlay_frame)
                processed += 1
                log_progress(processed, total_frames, device, "images")

            next_start_frame = initial_frame_idx
            handled_frames = set(labeled_frames)
            prompt_enabled = True

            with torch.inference_mode(), inference_context(device):

                while next_start_frame < total_frames:
                    repropagate = False

                    for frame_idx, object_ids, mask_logits in (
                        predictor.propagate_in_video(
                            state,
                            start_frame_idx=next_start_frame,
                        )
                    ):

                        if frame_idx >= total_frames:
                            break

                        original_path = image_paths[frame_idx]
                        original_frame = cv2.imread(str(original_path))

                        if original_frame is None:
                            raise RuntimeError(
                                f"Could not read image: {original_path}"
                            )

                        object_masks = masks_from_output(
                            object_ids,
                            mask_logits,
                        )
                        mask = mask_from_logits(mask_logits, width, height)

                        should_repropagate, next_obj_id, prompt_enabled = maybe_prompt_frame(
                            original_frame,
                            frame_idx,
                            total_frames,
                            mask,
                            object_ids,
                            object_masks,
                            predictor,
                            state,
                            device,
                            min_mask_ratio,
                            handled_frames,
                            prompt_enabled,
                            next_obj_id,
                        )
                        if should_repropagate:
                            next_start_frame = frame_idx
                            repropagate = True
                            break

                        save_binary_mask(mask, output_dir / original_path.name)

                        # Convert grayscale mask to BGR for MP4.
                        mask_video_frame = cv2.cvtColor(
                            mask,
                            cv2.COLOR_GRAY2BGR,
                        )

                        mask_writer.write(mask_video_frame)

                        overlay_frame = overlay_masks(
                            original_frame,
                            object_masks,
                        )

                        if overlay_frame.shape[:2] != (height, width):
                            overlay_frame = cv2.resize(
                                overlay_frame,
                                (width, height),
                                interpolation=cv2.INTER_LINEAR,
                            )

                        overlay_writer.write(overlay_frame)

                        processed += 1
                        next_start_frame = frame_idx + 1
                        log_progress(processed, total_frames, device, "images")

                    if not repropagate:
                        break

        finally:
            mask_writer.release()
            overlay_writer.release()

        predictor.reset_state(state)

        if processed == 0:
            raise RuntimeError(
                "SAM 2 did not produce any masks."
            )

        print("\nProcessing complete.")
        print(f"Individual masks: {output_dir}")
        print(f"Mask video: {mask_video_output}")
        print(f"Masked overlay video: {overlay_video_output}")


def process_video(
    video_path: Path,
    output_path: Path,
    predictor,
    device,
    min_mask_ratio: float = 0.001,
):

    mask_dir = video_path.with_name(
        f"{video_path.stem}_masks"
    )

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    fps = capture.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 30.0

    width = int(
        capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    frame_count = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    writer = None

    try:

        with torch.inference_mode(), inference_context(device):

            state = predictor.init_state(
                video_path=str(video_path)
            )

        last_read_idx = -1

        def read_video_frame(idx: int):
            nonlocal last_read_idx
            if idx < 0 or (frame_count > 0 and idx >= frame_count):
                return None
            if idx != last_read_idx + 1:
                capture.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = capture.read()
            if not ok:
                return None
            last_read_idx = idx
            return frame

        initial = select_initial_frame(
            read_video_frame,
            frame_count,
            predictor,
            state,
            device,
        )
        if initial is None:
            print("No points selected.")
            predictor.reset_state(state)
            return
        initial_frame_idx, next_obj_id, labeled_frames = initial

        mask_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        if not writer.isOpened():
            raise RuntimeError(
                f"Could not create output video: {output_path}"
            )

        # The capture must be reset because we seeked during selection.
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

        reverse_results = propagate_reverse_prefix(
            predictor,
            state,
            device,
            initial_frame_idx,
            width,
            height,
        )

        wrote = 0
        blank_mask = np.zeros((height, width), dtype=np.uint8)
        for idx in range(initial_frame_idx):
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(
                    "Video decoder returned fewer frames than expected."
                )
            binary_mask, masks = reverse_results.pop(idx, (blank_mask, {}))
            save_binary_mask(binary_mask, mask_dir / f"{idx:06d}.png")
            writer.write(overlay_masks(frame, masks))
            wrote += 1
            log_progress(wrote, frame_count, device, "frames")

        next_start_frame = initial_frame_idx
        handled_frames = set(labeled_frames)
        prompt_enabled = True
        cached_frame_idx = None
        cached_frame = None

        with torch.inference_mode(), inference_context(device):

            while True:
                repropagate = False

                for frame_idx, object_ids, mask_logits in (
                    predictor.propagate_in_video(
                        state,
                        start_frame_idx=next_start_frame,
                    )
                ):

                    if cached_frame is not None and frame_idx == cached_frame_idx:
                        frame = cached_frame
                        cached_frame = None
                        cached_frame_idx = None
                    else:
                        ok, frame = capture.read()
                        if not ok:
                            raise RuntimeError(
                                "Video decoder returned fewer frames than SAM 2."
                            )

                    masks = masks_from_output(
                        object_ids,
                        mask_logits,
                    )
                    binary_mask = mask_from_logits(mask_logits, width, height)

                    should_repropagate, next_obj_id, prompt_enabled = maybe_prompt_frame(
                        frame,
                        frame_idx,
                        frame_count,
                        binary_mask,
                        object_ids,
                        masks,
                        predictor,
                        state,
                        device,
                        min_mask_ratio,
                        handled_frames,
                        prompt_enabled,
                        next_obj_id,
                    )
                    if should_repropagate:
                        cached_frame_idx = frame_idx
                        cached_frame = frame
                        next_start_frame = frame_idx
                        repropagate = True
                        break

                    save_binary_mask(
                        binary_mask,
                        mask_dir / f"{frame_idx:06d}.png",
                    )

                    writer.write(
                        overlay_masks(frame, masks)
                    )

                    wrote += 1
                    next_start_frame = frame_idx + 1
                    log_progress(wrote, frame_count, device, "frames")

                if not repropagate:
                    break

        predictor.reset_state(state)

        if wrote == 0:
            raise RuntimeError(
                "SAM 2 did not produce any video frames."
            )

        print(f"Saved masked video: {output_path}")
        print(f"Saved binary masks: {mask_dir}")

    finally:

        capture.release()
        if writer is not None:
            writer.release()


def main():

    repo_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description=(
            "Select objects in a video or image folder "
            "and propagate SAM 2 masks."
        )
    )

    parser.add_argument(
        "input",
        type=Path,
        help="Input MP4 video or image folder",
    )

    parser.add_argument(
        "--model-size",
        choices=MODEL_CONFIGS,
        default="base_plus",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Output video path or image mask folder",
    )

    parser.add_argument(
        "--min-mask-ratio",
        type=float,
        default=0.001,
        help=(
            "Minimum foreground mask area fraction (0.0 to 1.0) before "
            "prompting for a label (default: 0.001 = 0.1%% of frame; "
            "0 prompts only when mask is empty)."
        ),
    )

    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        help=(
            "Number of frames to skip between kept frames in an image folder "
            "(default: 0, process all frames; e.g., 1 alternates every 2nd frame)."
        ),
    )

    args = parser.parse_args()

    if not 0.0 <= args.min_mask_ratio <= 1.0:
        parser.error("--min-mask-ratio must be between 0.0 and 1.0.")

    if args.skip < 0:
        parser.error("--skip must be 0 or greater.")

    input_path = args.input.expanduser().resolve()

    if not input_path.exists():
        parser.error(
            f"Input does not exist: {input_path}"
        )

    checkpoint = args.checkpoint or (
        repo_root
        / "checkpoints"
        / f"sam2.1_hiera_{args.model_size}.pt"
    )

    checkpoint = checkpoint.expanduser().resolve()

    if not checkpoint.is_file():
        parser.error(
            f"Checkpoint not found: {checkpoint}"
        )

    device = choose_device()

    # Log initial CUDA memory status
    if device.type == "cuda":
        print(f"[Memory] CUDA allocated before load: {torch.cuda.memory_allocated(device) / (1024**2):.2f} MB", flush=True)
        print(f"[Memory] CUDA reserved before load: {torch.cuda.memory_reserved(device) / (1024**2):.2f} MB", flush=True)

    print(
        f"Loading {args.model_size} model on {device}...",
        flush=True,
    )

    try:
        predictor = build_sam2_video_predictor(
            MODEL_CONFIGS[args.model_size],
            str(checkpoint),
            device=device,
            hydra_overrides_extra=["++model.add_all_frames_to_correct_as_cond=true"],
        )
    except RuntimeError as e:
        # Catch out-of-memory errors and provide guidance
        if "out of memory" in str(e).lower():
            print("[Error] CUDA out‑of‑memory while loading the model.", file=sys.stderr)
            print("Consider reducing the model size or running on CPU.", file=sys.stderr)
        raise

    # Log CUDA memory after model load
    if device.type == "cuda":
        print(f"[Memory] CUDA allocated after load: {torch.cuda.memory_allocated(device) / (1024**2):.2f} MB", flush=True)
        print(f"[Memory] CUDA reserved after load: {torch.cuda.memory_reserved(device) / (1024**2):.2f} MB", flush=True)
        # Optionally, empty cache to free unused memory
        torch.cuda.empty_cache()


    if input_path.is_dir():

        process_image_folder(
            input_path,
            predictor,
            device,
            args.output.expanduser().resolve()
            if args.output else None,
            min_mask_ratio=args.min_mask_ratio,
            skip=args.skip,
        )

    elif input_path.suffix.lower() == ".mp4":

        if args.skip > 0:
            print(
                "Warning: --skip only applies to image folder inputs; ignoring --skip for MP4 video.",
                file=sys.stderr,
            )

        video_dir = input_path.with_name(
            f"{input_path.stem}_videos"
        )

        output_path = args.output or (
            video_dir
            / f"{input_path.stem}_masked.mp4"
        )

        output_path = output_path.expanduser().resolve()

        if output_path == input_path:
            parser.error(
                "Output cannot overwrite input video."
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        process_video(
            input_path,
            output_path,
            predictor,
            device,
            min_mask_ratio=args.min_mask_ratio,
        )

    else:

        parser.error(
            "Input must be an MP4 video or an image folder."
        )


if __name__ == "__main__":

    try:
        main()

    except ImportError as error:

        print(
            f"Missing dependency: {error}",
            file=sys.stderr,
        )

        raise SystemExit(1)
