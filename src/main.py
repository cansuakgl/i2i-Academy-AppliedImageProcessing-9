import re
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from functools import lru_cache
from io import StringIO
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OCR_ENGINE = "easyocr"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
warnings.filterwarnings("ignore")


def resolve_default_image_path() -> Path:
    for extension in ("jpeg", "jpg", "png", "bmp"):
        candidate = PROJECT_ROOT / "docs" / f"sample.{extension}"
        if candidate.exists():
            return candidate
    return PROJECT_ROOT / "docs" / "sample.jpg"


IMAGE_PATH = resolve_default_image_path()


def load_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return image


def preprocess_for_edges(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(blurred, 30, 200)
    return gray, blurred, edges


def build_plate_mask(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    square_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)

    gradient_x = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3)
    gradient_x = np.absolute(gradient_x)
    gradient_x = cv2.normalize(gradient_x, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")

    gradient_x = cv2.GaussianBlur(gradient_x, (5, 5), 0)
    closed = cv2.morphologyEx(gradient_x, cv2.MORPH_CLOSE, rect_kernel)
    _, thresholded = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    thresholded = cv2.morphologyEx(thresholded, cv2.MORPH_CLOSE, rect_kernel, iterations=1)
    thresholded = cv2.erode(thresholded, square_kernel, iterations=1)
    thresholded = cv2.dilate(thresholded, square_kernel, iterations=2)

    return blackhat, gradient_x, thresholded


def contour_to_box(contour: np.ndarray) -> tuple[int, int, int, int]:
    rect = cv2.minAreaRect(contour)
    points = cv2.boxPoints(rect).astype(np.int32)
    x, y, w, h = cv2.boundingRect(points)
    return x, y, w, h


def expand_box(box: tuple[int, int, int, int], image_shape: tuple[int, int, int], padding: int = 8) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x1 = max(x - padding, 0)
    y1 = max(y - padding, 0)
    x2 = min(x + w + padding, image_shape[1])
    y2 = min(y + h + padding, image_shape[0])
    return x1, y1, x2 - x1, y2 - y1


def box_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0.0

    intersection = (right - left) * (bottom - top)
    union = (aw * ah) + (bw * bh) - intersection
    return intersection / union if union else 0.0


def score_candidate(
    box: tuple[int, int, int, int],
    contour: np.ndarray,
    gray: np.ndarray,
    mask: np.ndarray,
) -> float:
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return -1.0

    image_h, image_w = gray.shape[:2]
    aspect_ratio = w / float(h)
    relative_area = (w * h) / float(image_w * image_h)
    contour_area = cv2.contourArea(contour)
    rect_area = float(w * h)
    extent = contour_area / rect_area if rect_area else 0.0
    center_y = (y + h / 2.0) / image_h

    roi_gray = gray[y:y + h, x:x + w]
    roi_mask = mask[y:y + h, x:x + w]
    if roi_gray.size == 0 or roi_mask.size == 0:
        return -1.0

    brightness = float(np.mean(roi_gray))
    stroke_density = float(np.count_nonzero(roi_mask)) / roi_mask.size
    contrast = float(np.std(roi_gray))

    score = 0.0

    if 2.0 <= aspect_ratio <= 6.5:
        score += 5.0
    elif 1.6 <= aspect_ratio <= 7.5:
        score += 2.5

    if 0.003 <= relative_area <= 0.08:
        score += 3.0

    if 0.2 <= extent <= 0.95:
        score += 2.0

    if 0.08 <= stroke_density <= 0.8:
        score += 2.5

    if brightness >= 70:
        score += 1.5

    if contrast >= 25:
        score += 1.5

    score -= abs(center_y - 0.62) * 4.0
    return score


def find_plate_candidates(
    gray: np.ndarray,
    plate_mask: np.ndarray,
    image_shape: tuple[int, int, int],
) -> list[tuple[float, tuple[int, int, int, int]]]:
    contours, _ = cv2.findContours(plate_mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scored_candidates: list[tuple[float, tuple[int, int, int, int]]] = []

    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:40]:
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
        if len(approximation) < 4:
            continue

        box = contour_to_box(approximation)
        score = score_candidate(box, contour, gray, plate_mask)
        if score < 5.0:
            continue

        scored_candidates.append((score, expand_box(box, image_shape)))

    deduplicated: list[tuple[float, tuple[int, int, int, int]]] = []
    for score, box in sorted(scored_candidates, key=lambda item: item[0], reverse=True):
        if any(box_iou(box, existing_box) > 0.4 for _, existing_box in deduplicated):
            continue
        deduplicated.append((score, box))

    if not deduplicated:
        raise RuntimeError("Could not find any rectangular plate candidates.")

    return deduplicated[:10]


def crop_region(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    return image[y:y + h, x:x + w]


def add_white_border(image: np.ndarray, border: int = 10) -> np.ndarray:
    return cv2.copyMakeBorder(image, border, border, border, border, cv2.BORDER_CONSTANT, value=255)


def build_ocr_variants(plate_crop: np.ndarray) -> list[tuple[str, np.ndarray]]:
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    upscaled = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    filtered = cv2.bilateralFilter(upscaled, 9, 75, 75)

    _, otsu = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        filtered,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )
    inverted_otsu = cv2.bitwise_not(otsu)

    return [
        ("gray", add_white_border(upscaled)),
        ("filtered", add_white_border(filtered)),
        ("otsu", add_white_border(otsu)),
        ("adaptive", add_white_border(adaptive)),
        ("inverted_otsu", add_white_border(inverted_otsu)),
    ]


def clean_plate_text(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def score_plate_text(text: str) -> float:
    if not text:
        return -1.0

    score = 0.0
    length = len(text)
    digit_count = sum(character.isdigit() for character in text)
    alpha_count = sum(character.isalpha() for character in text)

    if 5 <= length <= 10:
        score += 4.0
    elif 4 <= length <= 12:
        score += 2.0

    if digit_count >= 2:
        score += 2.0
    if alpha_count >= 1:
        score += 1.0
    if digit_count >= 2 and alpha_count >= 1:
        score += 2.0

    score -= max(0, length - 10) * 0.5
    return score


@lru_cache(maxsize=1)
def get_easyocr_reader():
    import easyocr

    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        return easyocr.Reader(["en"], gpu=False)


def run_easyocr(plate_image: np.ndarray) -> str:
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        results = get_easyocr_reader().readtext(plate_image, detail=0, paragraph=False)
    return clean_plate_text("".join(results))


def run_pytesseract(plate_image: np.ndarray) -> str:
    import pytesseract

    config = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    text = pytesseract.image_to_string(plate_image, config=config)
    return clean_plate_text(text)


def run_ocr_once(plate_image: np.ndarray, engine: str) -> tuple[str, str]:
    errors: list[str] = []
    engines = ["pytesseract", "easyocr"] if engine == "auto" else [engine]

    for selected_engine in engines:
        try:
            if selected_engine == "easyocr":
                text = run_easyocr(plate_image)
            elif selected_engine == "pytesseract":
                text = run_pytesseract(plate_image)
            else:
                raise ValueError(f"Unsupported OCR engine: {selected_engine}")

            if text:
                return text, selected_engine
            errors.append(f"{selected_engine}: OCR returned no characters")
        except Exception as exc:
            errors.append(f"{selected_engine}: {exc}")

    raise RuntimeError(" | ".join(errors))


def choose_best_candidate(
    image: np.ndarray,
    candidate_boxes: list[tuple[float, tuple[int, int, int, int]]],
    ocr_engine: str,
) -> tuple[tuple[int, int, int, int], np.ndarray, list[tuple[str, np.ndarray]], str, str, str]:
    best_result = None
    failure_messages: list[str] = []

    for index, (shape_score, box) in enumerate(candidate_boxes, start=1):
        crop = crop_region(image, box)
        variants = build_ocr_variants(crop)

        for variant_name, variant_image in variants:
            try:
                text, engine_used = run_ocr_once(variant_image, ocr_engine)
            except Exception as exc:
                failure_messages.append(f"candidate {index} / {variant_name}: {exc}")
                continue

            text_score = score_plate_text(text)
            total_score = shape_score + text_score
            if best_result is None or total_score > best_result["total_score"]:
                best_result = {
                    "box": box,
                    "crop": crop,
                    "variants": variants,
                    "text": text,
                    "engine": engine_used,
                    "variant_name": variant_name,
                    "total_score": total_score,
                }

    if best_result is None:
        raise RuntimeError("OCR failed for every plate candidate. " + " | ".join(failure_messages))

    return (
        best_result["box"],
        best_result["crop"],
        best_result["variants"],
        best_result["text"],
        best_result["engine"],
        best_result["variant_name"],
    )


def save_outputs(
    original: np.ndarray,
    candidate_boxes: list[tuple[float, tuple[int, int, int, int]]],
    chosen_box: tuple[int, int, int, int],
    ocr_variants: list[tuple[str, np.ndarray]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    annotated = original.copy()
    for _, (x, y, w, h) in candidate_boxes:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 0, 0), 1)

    x, y, w, h = chosen_box
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imwrite(str(output_dir / "detected_plate_box.jpg"), annotated)
    for variant_name, variant_image in ocr_variants:
        if variant_name == "otsu":
            cv2.imwrite(str(output_dir / "ocr_otsu.jpg"), variant_image)
            break


def main() -> int:
    try:
        original = load_image(IMAGE_PATH)
        gray, blurred, edges = preprocess_for_edges(original)
        blackhat, gradient_x, plate_mask = build_plate_mask(gray)
        candidate_boxes = find_plate_candidates(gray, plate_mask, original.shape)
        chosen_box, chosen_crop, ocr_variants, plate_text, engine_used, variant_used = choose_best_candidate(
            original,
            candidate_boxes,
            OCR_ENGINE,
        )

        save_outputs(
            original,
            candidate_boxes,
            chosen_box,
            ocr_variants,
            OUTPUT_DIR,
        )
        print(f"Recognized license plate: {plate_text}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
