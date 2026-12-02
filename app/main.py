import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .model import ExpressionPredictor, InvalidImage, ModelMetadata


PROJECT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_DIR / "static"
MAX_IMAGE_BYTES = 4 * 1024 * 1024
logger = logging.getLogger(__name__)


async def read_image_bytes(request: Request) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Ukuran file melebihi 4 MB.")
        data.extend(chunk)
    if not data:
        raise HTTPException(400, "Pilih foto atau ambil frame webcam terlebih dahulu.")
    return bytes(data)


def create_app(predictor_factory=ExpressionPredictor):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        model_path = Path(os.environ.get("MODEL_PATH", PROJECT_DIR / "models" / "rafdb_emotion_cnn.tflite"))
        metadata_path = Path(os.environ.get("MODEL_METADATA_PATH", PROJECT_DIR / "models" / "rafdb_metadata.json"))
        app.state.predictor = None
        app.state.metadata = None
        app.state.error = None
        try:
            app.state.metadata = ModelMetadata.read(metadata_path)
            app.state.predictor = await run_in_threadpool(predictor_factory, model_path, app.state.metadata)
        except FileNotFoundError as error:
            app.state.error = f"Letakkan {Path(error.filename).name if error.filename else model_path.name} di folder models, lalu jalankan ulang."
            logger.warning("Model belum siap: %s", error)
        except Exception:
            app.state.error = "Model gagal dimuat. Periksa model, metadata, dan log terminal."
            logger.exception("Model gagal dimuat")
        yield

    webapp = FastAPI(title="Analisis Ekspresi Wajah", version="1.0", lifespan=lifespan)
    webapp.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @webapp.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @webapp.get("/api/status")
    def status(request: Request):
        state = request.app.state
        return {
            "ready": state.predictor is not None,
            "dataset": state.metadata.dataset if state.metadata else None,
            "error": state.error,
        }

    @webapp.post("/api/predict")
    async def predict(request: Request, explain: bool = True):
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(503, request.app.state.error or "Model belum siap.")
        image = await read_image_bytes(request)
        try:
            return await run_in_threadpool(predictor.predict, image, explain)
        except InvalidImage as error:
            raise HTTPException(400, str(error)) from error
        except Exception as error:
            logger.exception("Prediksi gagal")
            raise HTTPException(500, "Prediksi gagal. Periksa log terminal.") from error

    return webapp


app = create_app()
