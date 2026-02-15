from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List

import streamlit as st
import yaml
from PIL import Image
from streamlit_drawable_canvas import st_canvas


DATASET_ROOT = Path("dataset")
IMAGES_DIR = DATASET_ROOT / "images" / "train"
LABELS_DIR = DATASET_ROOT / "labels" / "train"


def init_state() -> None:
    if "annotations" not in st.session_state:
        st.session_state.annotations = {}


def yolo_line_from_box(box: Dict, img_w: int, img_h: int, class_id: int = 0) -> str:
    x = box["left"]
    y = box["top"]
    w = box["width"]
    h = box["height"]

    x_center = (x + w / 2) / img_w
    y_center = (y + h / 2) / img_h
    width = w / img_w
    height = h / img_h

    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def save_dataset(uploaded_files: List, class_name: str) -> Path:
    if DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    for file in uploaded_files:
        image = Image.open(file).convert("RGB")
        image_name = Path(file.name).stem
        image_path = IMAGES_DIR / f"{image_name}.jpg"
        image.save(image_path, format="JPEG")

        boxes = st.session_state.annotations.get(file.name, [])
        lines = [
            yolo_line_from_box(box, image.width, image.height, class_id=0)
            for box in boxes
        ]
        label_path = LABELS_DIR / f"{image_name}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")

    data_yaml = {
        "path": str(DATASET_ROOT.resolve()),
        "train": "images/train",
        "val": "images/train",
        "names": {0: class_name},
        "nc": 1,
    }
    yaml_path = DATASET_ROOT / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return yaml_path


def train_model(data_yaml_path: Path, epochs: int, imgsz: int) -> str:
    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        project="runs",
        name="custom_detection",
        exist_ok=True,
    )
    return str(results.save_dir)


def main() -> None:
    st.set_page_config(page_title="Mini RoboLabel", layout="wide")
    st.title("Mini RoboLabel - تعليم نموذج كشف أجسام (PyTorch)")
    st.caption("حمّل صورك، ارسم البوكسات، ثم درّب نموذج YOLO بصيغة PT")

    init_state()

    with st.sidebar:
        st.header("الإعدادات")
        class_name = st.text_input("اسم الفئة", value="object")
        epochs = st.slider("عدد Epochs", min_value=1, max_value=200, value=20)
        imgsz = st.select_slider("حجم الصورة (imgsz)", options=[320, 416, 512, 640, 768], value=640)

    uploaded_files = st.file_uploader(
        "اختر مجموعة صور", type=["jpg", "jpeg", "png"], accept_multiple_files=True
    )

    if not uploaded_files:
        st.info("ابدأ برفع الصور من الأعلى.")
        return

    file_names = [f.name for f in uploaded_files]
    selected_name = st.selectbox("اختر صورة لوضع التحديدات", file_names)
    selected_file = next(f for f in uploaded_files if f.name == selected_name)

    image = Image.open(selected_file).convert("RGB")

    st.subheader(f"التحرير: {selected_name}")
    canvas_result = st_canvas(
        fill_color="rgba(255, 165, 0, 0.25)",
        stroke_width=2,
        stroke_color="#ff0000",
        background_image=image,
        update_streamlit=True,
        height=image.height,
        width=image.width,
        drawing_mode="rect",
        key=f"canvas_{selected_name}",
    )

    boxes = []
    if canvas_result.json_data and "objects" in canvas_result.json_data:
        for obj in canvas_result.json_data["objects"]:
            if obj.get("type") == "rect":
                boxes.append(
                    {
                        "left": float(obj["left"]),
                        "top": float(obj["top"]),
                        "width": float(obj["width"] * obj.get("scaleX", 1)),
                        "height": float(obj["height"] * obj.get("scaleY", 1)),
                    }
                )

    st.session_state.annotations[selected_name] = boxes
    st.write(f"عدد البوكسات الحالية: **{len(boxes)}**")

    st.divider()
    st.subheader("ملخص جميع الصور")
    for f in uploaded_files:
        count = len(st.session_state.annotations.get(f.name, []))
        st.write(f"- {f.name}: {count} بوكس")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("حفظ الداتا بصيغة YOLO"):
            yaml_path = save_dataset(uploaded_files, class_name=class_name)
            st.success(f"تم تجهيز الداتا في: {yaml_path}")

    with col2:
        if st.button("بدء التدريب (PT)"):
            yaml_path = save_dataset(uploaded_files, class_name=class_name)
            with st.spinner("جاري التدريب..."):
                save_dir = train_model(yaml_path, epochs=epochs, imgsz=imgsz)
            st.success(
                f"انتهى التدريب. ستجد best.pt داخل: {save_dir}/weights/best.pt"
            )


if __name__ == "__main__":
    main()
