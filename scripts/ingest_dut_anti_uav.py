import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "datasets/raw_module2/DUT-Anti-UAV"
UNIFIED_DIR = ROOT_DIR / "datasets/aerial/unified"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def convert_voc_xml_to_yolo(xml_path: Path, img_w: int, img_h: int) -> list[str]:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size_node = root.find("size")
    if size_node is not None:
        w_node, h_node = size_node.find("width"), size_node.find("height")
        if w_node is not None and h_node is not None:
            w_val, h_val = int(float(w_node.text)), int(float(h_node.text))
            if w_val > 0 and h_val > 0:
                img_w, img_h = w_val, h_val

    yolo_lines = []
    for obj in root.findall("object"):
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = max(0.0, float(bndbox.find("xmin").text))
        ymin = max(0.0, float(bndbox.find("ymin").text))
        xmax = min(float(img_w), float(bndbox.find("xmax").text))
        ymax = min(float(img_h), float(bndbox.find("ymax").text))

        bw, bh = xmax - xmin, ymax - ymin
        if bw <= 1.0 or bh <= 1.0 or img_w <= 0 or img_h <= 0:
            continue

        xc = (xmin + bw / 2.0) / img_w
        yc = (ymin + bh / 2.0) / img_h
        yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {bw / img_w:.6f} {bh / img_h:.6f}")

    return yolo_lines


def ingest():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Missing directory: {RAW_DIR}")

    xml_files = sorted(RAW_DIR.rglob("*.xml"))
    if not xml_files:
        raise RuntimeError(f"No .xml files found under {RAW_DIR}. Extract train/val/test archives first.")

    stats = Counter()
    for split in ("train", "val", "test"):
        (UNIFIED_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (UNIFIED_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    for xml_path in xml_files:
        stem = xml_path.stem
        parent_dir = xml_path.parent
        candidate_dirs = [parent_dir.parent / "img", parent_dir.parent / "images", parent_dir]

        img_path = None
        for cdir in candidate_dirs:
            if not cdir.exists():
                continue
            for ext in IMG_EXTS:
                for case_ext in (ext, ext.upper()):
                    candidate = cdir / f"{stem}{case_ext}"
                    if candidate.exists():
                        img_path = candidate
                        break
                if img_path:
                    break
            if img_path:
                break

        if img_path is None:
            stats["skipped"] += 1
            continue

        parts_lower = [p.lower() for p in xml_path.parts]
        if "val" in parts_lower:
            split = "val"
        elif "test" in parts_lower:
            split = "test"
        else:
            split = "train"

        img = cv2.imread(str(img_path))
        if img is None:
            stats["skipped"] += 1
            continue
        h, w = img.shape[:2]

        yolo_lines = convert_voc_xml_to_yolo(xml_path, w, h)
        new_stem = f"dut_{split}_{stem}"

        shutil.copy2(img_path, UNIFIED_DIR / "images" / split / f"{new_stem}{img_path.suffix.lower()}")
        (UNIFIED_DIR / "labels" / split / f"{new_stem}.txt").write_text(
            "\n".join(yolo_lines) + ("\n" if yolo_lines else "")
        )
        stats[f"{split}_imgs"] += 1
        stats[f"{split}_boxes"] += len(yolo_lines)

    for cache_file in (UNIFIED_DIR / "labels").glob("*.cache"):
        cache_file.unlink()
        print(f"Removed stale cache: {cache_file}")

    print("\n=== DUT Anti-UAV Ingestion Complete ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:<12}: {v}")


if __name__ == "__main__":
    ingest()