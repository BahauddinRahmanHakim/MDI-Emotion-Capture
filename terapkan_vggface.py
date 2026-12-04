import argparse
import ast
import re
from pathlib import Path
from textwrap import indent


METADATA_READER = """def read(cls, path: Path):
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
    return cls(data["model_name"], labels, shape, data["gradcam_layer"], data["dataset"])"""

PREPARE_FACE = """def prepare_face(face: np.ndarray) -> np.ndarray:
    # Decode menyediakan RGB. Konversi ke BGR dan pengurangan mean ada di model.
    channels = [
        np.asarray(
            Image.fromarray(face[..., channel].astype(np.float32)).resize(
                (224, 224), Image.Resampling.BILINEAR
            )
        )
        for channel in range(3)
    ]
    return np.stack(channels, axis=-1)[np.newaxis, ...]"""


def replace_once(source: str, before: str, after: str) -> str:
    if source.count(before) == 1:
        return source.replace(before, after, 1)
    if source.count(after) == 1:
        return source
    raise ValueError(f"Tidak menemukan bagian yang diharapkan {before!r}.")


def replace_function(source: str, node: ast.FunctionDef, replacement: str) -> str:
    lines = source.splitlines(keepends=True)
    return (
        "".join(lines[: node.lineno - 1])
        + indent(replacement, " " * node.col_offset)
        + "\n"
        + "".join(lines[node.end_lineno :])
    )


def migrate_model(source: str) -> str:
    parsed = ast.parse(source)
    model_metadata = next(
        item for item in parsed.body if isinstance(item, ast.ClassDef) and item.name == "ModelMetadata"
    )
    reader = next(
        item for item in model_metadata.body if isinstance(item, ast.FunctionDef) and item.name == "read"
    )
    prepare_face = next(
        item for item in parsed.body if isinstance(item, ast.FunctionDef) and item.name == "prepare_face"
    )
    edits = [(reader, METADATA_READER), (prepare_face, PREPARE_FACE)]
    for node, replacement in sorted(edits, key=lambda pair: pair[0].lineno, reverse=True):
        source = replace_function(source, node, replacement)
    return replace_once(source, "heatmap.shape != (12, 12)", "heatmap.shape != (14, 14)")


def migrate_main(source: str) -> str:
    source = replace_once(source, '"rafdb_emotion_cnn.tflite"', '"rafdb_vggface_emotion.tflite"')
    source = replace_once(source, '"rafdb_metadata.json"', '"rafdb_vggface_metadata.json"')
    source = source.replace("Gunakan rafdb_metadata.json", "Gunakan rafdb_vggface_metadata.json")
    status_field = '            "model_name": state.metadata.name if state.predictor is not None else None,'
    if status_field not in source:
        source = replace_once(
            source,
            '            "ready": state.predictor is not None,',
            '            "ready": state.predictor is not None,\n' + status_field,
        )
    return source


def migrate_html(source: str) -> str:
    if "Custom CNN" in source:
        source = replace_once(source, "Custom CNN", "VGGFace VGG16")
    elif "VGGFace VGG16" not in source:
        raise ValueError("Identitas model tidak ditemukan di header.")
    source = re.sub(
        r"<title>[^<]*</title>",
        "<title>Ekspresi · VGGFace VGG16 · RAF-DB</title>",
        source,
        count=1,
    )
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrasi webapp RAF-DB LiteRT ke VGGFace VGG16.")
    parser.add_argument("repo", nargs="?", default=".", type=Path, help="Folder repo Vercel yang berisi app dan static.")
    repo = parser.parse_args().repo.resolve()
    changes = {}
    transforms = {
        "app/model.py": migrate_model,
        "app/main.py": migrate_main,
        "static/index.html": migrate_html,
    }
    for filename, transform in transforms.items():
        path = repo / filename
        try:
            current = path.read_text(encoding="utf-8")
            updated = transform(current)
            if path.suffix == ".py":
                compile(updated, str(path), "exec")
        except (OSError, SyntaxError, StopIteration, ValueError) as error:
            parser.exit(1, f"Gagal memeriksa {filename}. Gunakan versi RAF-DB Vercel/LiteRT. {error}\n")
        if updated != current:
            changes[path] = updated

    for path, updated in changes.items():
        path.write_text(updated, encoding="utf-8")
        print(f"Diperbarui {path.relative_to(repo)}")
    if not changes:
        print("Perubahan VGGFace sudah terpasang.")


if __name__ == "__main__":
    main()
