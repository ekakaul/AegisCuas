from pathlib import Path
import yaml
from PIL import Image
import ultralytics.data.dataset as dataset_mod
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
Image.init()
dataset_mod.NUM_THREADS = 1


def train():
    cfg_path = ROOT_DIR / "configs/default.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    t_cfg = cfg["training"]
    m_cfg = cfg["model"]

    base_weights = Path(m_cfg["base_weights"])
    if not base_weights.is_absolute():
        base_weights = ROOT_DIR / base_weights

    data_yaml = Path(t_cfg["data_yaml"])
    if not data_yaml.is_absolute():
        data_yaml = ROOT_DIR / data_yaml

    model = YOLO(str(base_weights))

    model.train(
        data=str(data_yaml),
        epochs=t_cfg["epochs"],
        imgsz=m_cfg["imgsz"],
        batch=t_cfg["batch"],
        optimizer=t_cfg.get("optimizer", "AdamW"),
        lr0=t_cfg.get("lr0", 0.001),
        warmup_epochs=t_cfg.get("warmup_epochs", 2.0),
        scale=t_cfg.get("scale", 0.5),
        mosaic=t_cfg.get("mosaic", 1.0),
        device=m_cfg["device"],
        amp=t_cfg["amp"],
        workers=t_cfg["workers"],
        patience=t_cfg["patience"],
        project=str(ROOT_DIR / t_cfg["project"]),
        name=t_cfg["name"],
    )


if __name__ == "__main__":
    train()