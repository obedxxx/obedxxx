#!/usr/bin/env python3
import json
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import (
    BOTH,
    BOTTOM,
    END,
    LEFT,
    RIGHT,
    TOP,
    VERTICAL,
    X,
    Y,
    Button,
    Canvas,
    Frame,
    Label,
    Listbox,
    OptionMenu,
    Scrollbar,
    StringVar,
    Tk,
    filedialog,
    messagebox,
)

from PIL import Image, ImageTk

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

YOLO_VERSIONS = [
    "YOLOv1",
    "YOLOv2",
    "YOLOv3",
    "YOLOv4",
    "YOLOv5",
    "YOLOv6",
    "YOLOv7",
    "YOLOv8",
    "YOLOv9",
    "YOLOv10",
    "YOLOv11",
]

PRECISIONS = ["FP16", "FP32"]
AUTO_LABELS = ["head", "body", "face"]


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    rect_id: int | None = None


@dataclass
class ImageState:
    path: Path
    boxes: list[Box] = field(default_factory=list)


class AnnotatorApp:
    def __init__(self, root: Tk) -> None:
        self.root = root
        self.root.title("Simple YOLO Annotator")
        self.root.geometry("1200x800")

        self.images: list[ImageState] = []
        self.current_index = 0
        self.zoom = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.image_tk: ImageTk.PhotoImage | None = None
        self.image_obj: Image.Image | None = None

        self.drag_start: tuple[float, float] | None = None
        self.current_rect_id: int | None = None

        self.selected_class = StringVar(value="")
        self.auto_label = StringVar(value=AUTO_LABELS[0])
        self.auto_label_scope = StringVar(value="current")
        self.yolo_version = StringVar(value=YOLO_VERSIONS[-1])
        self.precision = StringVar(value=PRECISIONS[0])

        self._build_ui()
        self._bind_events()

    def _build_ui(self) -> None:
        toolbar = Frame(self.root)
        toolbar.pack(side=TOP, fill=X)

        Button(toolbar, text="Select Folder", command=self.select_folder).pack(
            side=LEFT, padx=4, pady=4
        )
        Button(toolbar, text="Select Images", command=self.select_files).pack(
            side=LEFT, padx=4, pady=4
        )
        Button(toolbar, text="Save Labels", command=self.save_labels).pack(
            side=LEFT, padx=4, pady=4
        )
        Button(toolbar, text="Export Meta", command=self.export_meta).pack(
            side=LEFT, padx=4, pady=4
        )

        Label(toolbar, text="YOLO:").pack(side=LEFT, padx=(16, 4))
        OptionMenu(toolbar, self.yolo_version, *YOLO_VERSIONS).pack(side=LEFT)

        Label(toolbar, text="Precision:").pack(side=LEFT, padx=(16, 4))
        OptionMenu(toolbar, self.precision, *PRECISIONS).pack(side=LEFT)

        Label(toolbar, text="Auto label:").pack(side=LEFT, padx=(16, 4))
        OptionMenu(toolbar, self.auto_label, *AUTO_LABELS).pack(side=LEFT)

        Label(toolbar, text="Scope:").pack(side=LEFT, padx=(16, 4))
        OptionMenu(toolbar, self.auto_label_scope, "current", "all").pack(side=LEFT)

        side_panel = Frame(self.root, width=240)
        side_panel.pack(side=LEFT, fill=Y)

        Label(side_panel, text="Classes").pack(side=TOP, pady=(6, 2))
        class_row = Frame(side_panel)
        class_row.pack(side=TOP, fill=X, padx=6)
        self.class_entry = StringVar()
        self.class_input = self._make_entry(class_row, self.class_entry)
        self.class_input.pack(side=LEFT, fill=X, expand=True)
        Button(class_row, text="Add", command=self.add_class).pack(side=LEFT, padx=4)

        self.class_list = Listbox(side_panel, height=10)
        self.class_list.pack(side=TOP, fill=X, padx=6, pady=4)
        self.class_list.bind("<<ListboxSelect>>", self.on_class_select)

        Button(side_panel, text="Delete Box", command=self.delete_selected_box).pack(
            side=TOP, padx=6, pady=4, fill=X
        )

        Label(side_panel, text="Images").pack(side=TOP, pady=(12, 2))
        image_frame = Frame(side_panel)
        image_frame.pack(side=TOP, fill=BOTH, expand=True, padx=6, pady=4)

        self.image_list = Listbox(image_frame)
        self.image_list.pack(side=LEFT, fill=BOTH, expand=True)
        self.image_list.bind("<<ListboxSelect>>", self.on_image_select)

        scrollbar = Scrollbar(image_frame, orient=VERTICAL, command=self.image_list.yview)
        scrollbar.pack(side=RIGHT, fill=Y)
        self.image_list.config(yscrollcommand=scrollbar.set)

        self.canvas = Canvas(self.root, bg="#1e1e1e")
        self.canvas.pack(side=RIGHT, fill=BOTH, expand=True)

        status_bar = Frame(self.root)
        status_bar.pack(side=BOTTOM, fill=X)
        self.status_label = Label(status_bar, text="Ready", anchor="w")
        self.status_label.pack(side=LEFT, fill=X, padx=6, pady=2, expand=True)

    def _make_entry(self, parent, text_var: StringVar):
        from tkinter import Entry

        return Entry(parent, textvariable=text_var)

    def _bind_events(self) -> None:
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        self.canvas.bind("<MouseWheel>", self.on_mouse_wheel)
        self.root.bind("<Up>", self.prev_image)
        self.root.bind("<Down>", self.next_image)

    def set_status(self, message: str) -> None:
        self.status_label.config(text=message)

    def select_folder(self) -> None:
        folder = filedialog.askdirectory()
        if not folder:
            return
        self.load_images(Path(folder))

    def select_files(self) -> None:
        files = filedialog.askopenfilenames(filetypes=[("Images", "*.jpg *.png *.jpeg *.bmp *.tif *.tiff *.webp")])
        if not files:
            return
        self.images = [ImageState(Path(path)) for path in files]
        self.refresh_image_list()
        self.load_image(0)

    def load_images(self, folder: Path) -> None:
        paths = [path for path in folder.iterdir() if path.suffix.lower() in SUPPORTED_EXTS]
        paths.sort()
        self.images = [ImageState(path) for path in paths]
        self.refresh_image_list()
        self.load_image(0)

    def refresh_image_list(self) -> None:
        self.image_list.delete(0, END)
        for image in self.images:
            self.image_list.insert(END, image.path.name)
        if self.images:
            self.image_list.selection_set(0)

    def load_image(self, index: int) -> None:
        if not self.images:
            return
        index = max(0, min(index, len(self.images) - 1))
        self.current_index = index
        self.image_list.selection_clear(0, END)
        self.image_list.selection_set(index)
        self.image_list.see(index)
        self.zoom = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.image_obj = Image.open(self.images[index].path).convert("RGB")
        self.render_image()
        self.draw_boxes()
        self.set_status(f"{self.images[index].path.name} ({index + 1}/{len(self.images)})")

    def render_image(self) -> None:
        if not self.image_obj:
            return
        w, h = self.image_obj.size
        zoomed = self.image_obj.resize(
            (int(w * self.zoom), int(h * self.zoom)),
            resample=Image.Resampling.LANCZOS,
        )
        self.image_tk = ImageTk.PhotoImage(zoomed)
        self.canvas.delete("image")
        self.canvas.create_image(
            self.pan_x,
            self.pan_y,
            anchor="nw",
            image=self.image_tk,
            tags="image",
        )

    def draw_boxes(self) -> None:
        self.canvas.delete("box")
        if not self.images:
            return
        for box in self.images[self.current_index].boxes:
            self._draw_box(box)

    def _draw_box(self, box: Box) -> None:
        if not self.image_obj:
            return
        x1, y1 = self._image_to_canvas(box.x1, box.y1)
        x2, y2 = self._image_to_canvas(box.x2, box.y2)
        rect_id = self.canvas.create_rectangle(
            x1,
            y1,
            x2,
            y2,
            outline="#00ff99",
            width=2,
            tags="box",
        )
        label_id = self.canvas.create_text(
            x1 + 4,
            y1 + 4,
            text=box.label,
            anchor="nw",
            fill="#00ff99",
            tags="box",
        )
        box.rect_id = rect_id
        self.canvas.tag_raise(label_id)

    def on_class_select(self, event) -> None:
        selection = self.class_list.curselection()
        if selection:
            self.selected_class.set(self.class_list.get(selection[0]))

    def add_class(self) -> None:
        name = self.class_entry.get().strip()
        if not name:
            return
        self.class_list.insert(END, name)
        self.class_entry.set("")
        if not self.selected_class.get():
            self.selected_class.set(name)

    def on_image_select(self, event) -> None:
        selection = self.image_list.curselection()
        if selection:
            self.load_image(selection[0])

    def prev_image(self, event=None) -> None:
        if self.current_index > 0:
            self.load_image(self.current_index - 1)

    def next_image(self, event=None) -> None:
        if self.current_index < len(self.images) - 1:
            self.load_image(self.current_index + 1)

    def on_mouse_down(self, event) -> None:
        self.drag_start = (event.x, event.y)
        self.current_rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#ffcc00", width=2, tags="box"
        )

    def on_mouse_drag(self, event) -> None:
        if not self.drag_start or not self.current_rect_id:
            return
        self.canvas.coords(self.current_rect_id, self.drag_start[0], self.drag_start[1], event.x, event.y)

    def on_mouse_up(self, event) -> None:
        if not self.drag_start or not self.current_rect_id or not self.image_obj:
            return
        x1, y1 = self._canvas_to_image(self.drag_start[0], self.drag_start[1])
        x2, y2 = self._canvas_to_image(event.x, event.y)
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if abs(x2 - x1) < 5 or abs(y2 - y1) < 5:
            self.canvas.delete(self.current_rect_id)
            self.current_rect_id = None
            return

        label = self.selected_class.get() or self.auto_label.get()
        if not label:
            messagebox.showwarning("Missing class", "Please add/select a class first.")
            self.canvas.delete(self.current_rect_id)
            self.current_rect_id = None
            return

        box = Box(x1=x1, y1=y1, x2=x2, y2=y2, label=label)
        self.images[self.current_index].boxes.append(box)
        self.canvas.delete(self.current_rect_id)
        self.current_rect_id = None
        self._draw_box(box)
        self.set_status(f"Box added ({label})")

    def on_mouse_wheel(self, event) -> None:
        if not self.image_obj:
            return
        factor = 1.1 if event.delta > 0 else 0.9
        new_zoom = min(max(self.zoom * factor, 0.2), 8.0)
        if new_zoom == self.zoom:
            return

        mouse_x, mouse_y = event.x, event.y
        img_x, img_y = self._canvas_to_image(mouse_x, mouse_y)

        self.zoom = new_zoom
        self.pan_x = mouse_x - img_x * self.zoom
        self.pan_y = mouse_y - img_y * self.zoom
        self.render_image()
        self.draw_boxes()

    def delete_selected_box(self) -> None:
        if not self.images:
            return
        boxes = self.images[self.current_index].boxes
        if not boxes:
            return
        boxes.pop()
        self.draw_boxes()
        self.set_status("Last box removed")

    def _image_to_canvas(self, x: float, y: float) -> tuple[float, float]:
        return x * self.zoom + self.pan_x, y * self.zoom + self.pan_y

    def _canvas_to_image(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.pan_x) / self.zoom, (y - self.pan_y) / self.zoom

    def save_labels(self) -> None:
        if not self.images:
            return
        output_dir = filedialog.askdirectory()
        if not output_dir:
            return
        output_path = Path(output_dir)
        class_names = [self.class_list.get(i) for i in range(self.class_list.size())]
        for image_state in self.images:
            if not image_state.boxes:
                continue
            label_lines = []
            image = Image.open(image_state.path)
            width, height = image.size
            for box in image_state.boxes:
                class_index = class_names.index(box.label) if box.label in class_names else 0
                x_center = (box.x1 + box.x2) / 2 / width
                y_center = (box.y1 + box.y2) / 2 / height
                box_w = (box.x2 - box.x1) / width
                box_h = (box.y2 - box.y1) / height
                label_lines.append(
                    f"{class_index} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}"
                )
            label_file = output_path / f"{image_state.path.stem}.txt"
            label_file.write_text("\n".join(label_lines))
        classes_file = output_path / "classes.txt"
        classes_file.write_text("\n".join(class_names))
        self.set_status(f"Labels saved to {output_path}")

    def export_meta(self) -> None:
        data = {
            "yolo_version": self.yolo_version.get(),
            "precision": self.precision.get(),
            "auto_label": self.auto_label.get(),
            "images": [
                {
                    "path": str(image_state.path),
                    "boxes": [
                        {
                            "x1": box.x1,
                            "y1": box.y1,
                            "x2": box.x2,
                            "y2": box.y2,
                            "label": box.label,
                        }
                        for box in image_state.boxes
                    ],
                }
                for image_state in self.images
            ],
        }
        file_path = filedialog.asksaveasfilename(
            defaultextension=".json", filetypes=[("JSON", "*.json")]
        )
        if not file_path:
            return
        Path(file_path).write_text(json.dumps(data, ensure_ascii=False, indent=2))
        self.set_status(f"Metadata saved to {file_path}")


def main() -> None:
    root = Tk()
    app = AnnotatorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
