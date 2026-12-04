import base64
import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError


logger = logging.getLogger(__name__)


class InvalidImage(ValueError):
    pass


class ModelStartupError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ModelMetadata:
    name: str
    labels: tuple[str, ...]
    input_shape: tuple[int, int, int]
    gradcam_layer: str
    dataset: str

    @classmethod
    def read(cls, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        labels = tuple(data["classes_in_output_order"])
        shape = tuple(data["input_shape_hwc"])
        expected_labels = {"angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"}
        if len(labels) != len(expected_labels) or set(labels) != expected_labels:
            raise ValueError("Metadata RAF-DB harus memuat tujuh label ekspresi.")
        if (
            data["model_name"] != "vggface_rafdb"
            or data["dataset"] != "shuvoalok/raf-db-dataset"
            or data["gradcam_layer"] != "gradcam_features"
            or data["output"] != "logits"
        ):
            raise ValueError("Gunakan metadata dari notebook VGGFace RAF-DB.")
        if shape != (224, 224, 3) or data["color_space"] != "RGB" or data["input_pixel_range"] != [0, 255]:
            raise ValueError("VGGFace RAF-DB membutuhkan input RGB 224 × 224 pada rentang 0–255.")
        return cls(data["model_name"], labels, shape, data["gradcam_layer"], data["dataset"])


def decode_image(content: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(content), formats=["JPEG", "PNG", "WEBP"]) as source:
            if source.width * source.height > 20_000_000:
                raise InvalidImage("Resolusi foto terlalu besar. Gunakan foto hingga 20 megapiksel.")
            source = ImageOps.exif_transpose(source).convert("RGB")
            source.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
            return np.asarray(source, dtype=np.uint8)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
        raise InvalidImage("Gambar gagal dibuka. Gunakan file JPG, PNG, atau WebP yang valid.") from error


def crop_face(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, width, height = box
    pad = round(0.10 * max(width, height))
    image_h, image_w = image.shape[:2]
    return image[max(0, y - pad):min(image_h, y + height + pad),
                 max(0, x - pad):min(image_w, x + width + pad)]


def prepare_face(face: np.ndarray) -> np.ndarray:
    # Decode menyediakan RGB. Konversi ke BGR dan pengurangan mean ada di model.
    channels = [
        np.asarray(
            Image.fromarray(face[..., channel].astype(np.float32)).resize(
                (224, 224), Image.Resampling.BILINEAR
            )
        )
        for channel in range(3)
    ]
    return np.stack(channels, axis=-1)[np.newaxis, ...]


def image_png(image: Image.Image) -> str:
    data = io.BytesIO()
    image.save(data, format="PNG")
    return base64.b64encode(data.getvalue()).decode("ascii")


def annotate_face(image: np.ndarray, box: tuple[int, int, int, int], label: str, score: float) -> str:
    annotated = Image.fromarray(image)
    original_width, original_height = annotated.size
    annotated.thumbnail((800, 800), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(annotated)
    scale_x = annotated.width / original_width
    scale_y = annotated.height / original_height
    source_x, source_y, source_width, source_height = box
    x, width = round(source_x * scale_x), round(source_width * scale_x)
    y, height = round(source_y * scale_y), round(source_height * scale_y)
    border = max(2, round(max(annotated.size) / 260))
    font = ImageFont.load_default(size=max(12, min(28, round(max(annotated.size) / 34))))
    caption = f"{label}  {score:.1%}"
    text_box = draw.textbbox((0, 0), caption, font=font)
    tag_width = text_box[2] + border * 4
    tag_height = text_box[3] - text_box[1] + border * 4
    tx = max(0, min(x, annotated.width - tag_width))
    ty = max(0, y - tag_height)
    draw.rectangle((x, y, x + width, y + height), outline="#31e6ac", width=border)
    draw.rectangle((tx, ty, tx + tag_width, ty + tag_height), fill="#123b34")
    draw.text((tx + border * 2, ty + border * 2 - text_box[1]), caption, fill="white", font=font)
    return image_png(annotated)


def render_gradcam(face: np.ndarray, heatmap: np.ndarray) -> str:
    height, width = face.shape[:2]
    strength = np.clip(cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_LINEAR), 0, 1)
    heat_rgb = cv2.cvtColor(
        cv2.applyColorMap((strength * 255).astype(np.uint8), cv2.COLORMAP_TURBO),
        cv2.COLOR_BGR2RGB,
    )
    opacity = 0.55 * strength[..., np.newaxis]
    overlay = ((1 - opacity) * face + opacity * heat_rgb).astype(np.uint8)
    panel_size, gap, padding = 224, 12, 14
    sheet = Image.new("RGB", (panel_size * 3 + gap * 2 + padding * 2, panel_size + 56), "#111d28")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    for index, (title, pixels) in enumerate(zip(
        ("Crop wajah", "Heatmap Grad-CAM", "Overlay"), (face, heat_rgb, overlay), strict=True
    )):
        x = padding + index * (panel_size + gap)
        draw.text((x, 13), title, fill="#e6f2ef", font=font)
        panel = ImageOps.contain(Image.fromarray(pixels), (panel_size, panel_size))
        sheet.paste(panel, (x + (panel_size - panel.width) // 2, 37 + (panel_size - panel.height) // 2))
    return image_png(sheet)


class ExpressionPredictor:
    def __init__(self, model_path: Path, metadata: ModelMetadata):
        if not model_path.is_file():
            raise ModelStartupError(
                "missing_model",
                f"File {model_path.name} tidak ditemukan. Periksa folder models di repo dan setting MODEL_PATH.",
            )

        try:
            with model_path.open("rb") as file:
                header = file.read(128)
        except OSError as error:
            raise ModelStartupError("model_read_failed", "File model ada, tetapi tidak dapat dibaca.") from error
        if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ModelStartupError(
                "git_lfs_pointer",
                "Deploy menerima pointer Git LFS. Tambahkan file .tflite biner hasil konversi secara langsung.",
            )
        if header[4:8] != b"TFL3":
            raise ModelStartupError(
                "invalid_model_format",
                "File model bukan biner TFLite. Jalankan notebook konversi lalu unggah file .tflite yang dihasilkannya.",
            )

        try:
            from ai_edge_litert.interpreter import Interpreter
        except (ImportError, OSError, RuntimeError) as error:
            raise ModelStartupError(
                "litert_unavailable",
                "Runtime LiteRT gagal diimpor. Periksa requirements.txt, Python 3.12, dan Runtime Logs.",
            ) from error

        self.metadata = metadata
        self.lock = Lock()
        try:
            self.interpreter = Interpreter(model_path=str(model_path), num_threads=1)
            signatures = self.interpreter.get_signature_list()
        except (OSError, RuntimeError, ValueError) as error:
            raise ModelStartupError(
                "litert_load_failed", "LiteRT gagal membuka file model. Periksa Runtime Logs."
            ) from error
        signature = signatures.get("predict", {})
        if set(signature.get("inputs", [])) != {"face"} or set(signature.get("outputs", [])) != {"heatmap", "logits"}:
            logger.error("Signature LiteRT yang ditemukan pada %s: %s", model_path.name, signatures)
            raise ModelStartupError(
                "invalid_signature",
                "File model tidak punya signature predict dengan face, logits, dan heatmap. Gunakan hasil notebook konversi.",
            )
        try:
            self.run = self.interpreter.get_signature_runner("predict")
            result = self.run(face=np.zeros((1, *metadata.input_shape), dtype=np.float32))
        except (OSError, RuntimeError, ValueError) as error:
            raise ModelStartupError(
                "model_warmup_failed", "Model terbuka, tetapi gagal memproses input uji. Periksa Runtime Logs."
            ) from error
        logits, heatmap = result["logits"], result["heatmap"]
        if logits.shape != (1, len(metadata.labels)) or not np.isfinite(logits).all():
            raise ModelStartupError("invalid_logits", "Skor dari model tidak cocok dengan tujuh kelas pada metadata.")
        if heatmap.shape != (14, 14) or not np.isfinite(heatmap).all():
            raise ModelStartupError("invalid_heatmap", "Heatmap dari model tidak cocok dengan konfigurasi RAF-DB.")

        try:
            cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            self.detector = cv2.CascadeClassifier(str(cascade))
        except (AttributeError, cv2.error) as error:
            raise ModelStartupError(
                "face_detector_unavailable", "Detektor wajah OpenCV gagal dimuat. Periksa versi OpenCV dan Runtime Logs."
            ) from error
        if self.detector.empty():
            raise ModelStartupError(
                "face_detector_unavailable", "File Haar Cascade tidak terbaca oleh OpenCV."
            )

    def _forward(self, face: np.ndarray, explain: bool):
        result = self.run(face=prepare_face(face))
        logits = result["logits"][0]
        probabilities = np.exp(logits - np.max(logits))
        probabilities /= probabilities.sum()
        return probabilities, result["heatmap"] if explain else None

    def predict(self, content: bytes, explain: bool) -> dict:
        image = decode_image(content)
        height, width = image.shape[:2]
        grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        with self.lock:
            faces = self.detector.detectMultiScale(
                cv2.equalizeHist(grayscale), scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            if len(faces) == 0:
                return {"found": False, "image_width": width, "image_height": height}
            largest = max(faces, key=lambda face: face[2] * face[3])
            box = tuple(int(value) for value in largest)
            face = crop_face(image, box)
            scores, heatmap = self._forward(face, explain)

        class_index = int(np.argmax(scores))
        label = self.metadata.labels[class_index]
        score = float(scores[class_index])
        result = {
            "found": True, "image_width": width, "image_height": height,
            "box": box, "label": label, "score": score,
            "probabilities": [
                {"label": category, "score": float(value)}
                for category, value in zip(self.metadata.labels, scores, strict=True)
            ],
        }
        if heatmap is not None:
            result["prediction_png"] = annotate_face(image, box, label, score)
            result["gradcam_png"] = render_gradcam(face, heatmap)
        return result
