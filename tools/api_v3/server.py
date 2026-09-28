import asyncio
import logging
import wave
from asyncio import QueueFull
from contextlib import asynccontextmanager, suppress
from io import BytesIO

from typing import Annotated, Tuple

import numpy as np
from fastapi import FastAPI, Request, Depends
from fastapi.exceptions import RequestValidationError
from sqlalchemy import select, Result, func
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.responses import JSONResponse
from starlette.responses import Response as HTTPResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from tools.api_v3.inference import submit, cleanup_loop
from tools.api_v3.models import *
from tools.api_v3.persistence import get_db, PersistentModel, PersistentReferenceAudio
from tools.api_v3 import inference

logger = logging.getLogger(__name__)

v1_languages = ["auto", "en", "zh", "ja", "all_zh", "all_ja"]
new_languages = ["auto", "auto_yue", "en", "zh", "ja", "yue", "ko", "all_zh", "all_ja", "all_yue", "all_ko"]

@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_task = asyncio.create_task(cleanup_loop())
    try:
        yield
    finally:
        cleanup_task.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup_task

app = FastAPI(lifespan=lifespan)

def error_response(status_code: int, message: str, headers=None):
    return JSONResponse(status_code=status_code, content=Response(success=False,message=message,data=None,).model_dump(mode="json"), headers=headers)

@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc):
    message = "; ".join(
        f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
        for error in exc.errors()
    )
    return error_response(422, message)

@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc):
    return error_response(exc.status_code, str(exc.detail), headers=exc.headers)

@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc):
    logger.error("Unhandled API error",exc_info=(type(exc), exc, exc.__traceback__),)
    return error_response(500, "Internal server error")

@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    authorization = request.headers.get("Authorization")
    if authorization is None or (not authorization.startswith("Bearer ")):
        return JSONResponse(status_code=401, content=Response(success=False, message="Invalid token", data=None).model_dump(mode="json"))
    token = authorization.removeprefix("Bearer ")
    if token != request.app.state.token:
        return JSONResponse(status_code=401, content=Response(success=False, message="Invalid token", data=None).model_dump(mode="json"))
    return await call_next(request)

@app.get("/api/v3/status")
async def get_status(request: Request):
    device = request.app.state.device
    use_half_precision = request.app.state.use_half_precision
    return Response(success=True, message="", data={
        "running": True,
        "device": device,
        "use_half_precision": use_half_precision
    }).model_dump(mode="json")

@app.post("/api/v3/model/add")
async def add_model(model: Model, db: Annotated[AsyncSession, Depends(get_db)]):
    async with db.begin():
        result: Result[Tuple[PersistentModel]] = await db.execute(select(PersistentModel).where(PersistentModel.name == model.name))
        if result.scalar_one_or_none() is not None:
            return JSONResponse(status_code=409, content=Response(success=False, message="Duplicate model name", data=None).model_dump(mode="json"))
        persistent = PersistentModel(
            name=model.name,
            bert_base_path=model.bert_base_path,
            cnhuhbert_base_path=model.cnhuhbert_base_path,
            t2s_weights_path=model.t2s_weights_path,
            vits_weights_path=model.vits_weights_path,
            version=model.version
        )
        db.add(persistent)
        return Response(success=True, message="", data=None)

@app.delete("/api/v3/model/delete")
async def delete_model(name: str, db: Annotated[AsyncSession, Depends(get_db)]):
    async with db.begin():
        result: Result[Tuple[PersistentModel]] = await db.execute(select(PersistentModel).where(PersistentModel.name == name))
        model = result.scalar_one_or_none()
        if model is None:
            return JSONResponse(status_code=422, content=Response(success=False, message="Unknown model name", data=None).model_dump(mode="json"))
        await db.delete(model)
        return Response(success=True, message="", data=None)

@app.get("/api/v3/model/list")
async def get_models(limit: int = 20, offset: int = 0, db: AsyncSession = Depends(get_db)):
    if offset < 0:
        return JSONResponse(status_code=422, content=Response(success=False, message="Offset should be positive integer", data=None).model_dump(mode="json"))
    if limit <= 0 and limit != -1:
        return JSONResponse(status_code=422, content=Response(success=False, message="Limit should be -1 or positive integer", data=None).model_dump(mode="json"))
    results: Result[Tuple[PersistentModel]]
    if limit == -1:
        results = await db.execute(select(PersistentModel).order_by(PersistentModel.name).offset(offset))
    else:
        results = await db.execute(select(PersistentModel).order_by(PersistentModel.name).limit(limit).offset(offset))
    total = (await db.execute(select(func.count()).select_from(PersistentModel))).scalar_one()
    models = []
    for persistent in results.scalars().all():
        model = Model(
            name=persistent.name,
            bert_base_path=persistent.bert_base_path,
            cnhuhbert_base_path=persistent.cnhuhbert_base_path,
            t2s_weights_path=persistent.t2s_weights_path,
            vits_weights_path=persistent.vits_weights_path,
            version=persistent.version
        )
        models.append(model)
    return Response(success=True, message="", data={
        "total": total,
        "limit": limit,
        "offset": offset,
        "list": models,
    })

@app.post("/api/v3/reference/add")
async def add_reference_audio(reference: ReferenceAudio, db: Annotated[AsyncSession, Depends(get_db)]):
    async with db.begin():
        result: Result[Tuple[PersistentReferenceAudio]] = await db.execute(select(PersistentReferenceAudio).where(PersistentReferenceAudio.name == reference.name))
        if result.scalar_one_or_none() is not None:
            return JSONResponse(status_code=409, content=Response(success=False, message="Duplicate reference audio name", data=None).model_dump(mode="json"))
        if reference.language not in v1_languages and reference.language not in new_languages:
            return JSONResponse(status_code=422, content=Response(success=False, message="Unsupported language", data=None).model_dump(mode="json"))
        persistent = PersistentReferenceAudio(
            name=reference.name,
            source_type=reference.source.type,
            source_content=reference.source.content,
            text=reference.text,
            language=reference.language,
            auxiliary=reference.auxiliary
        )
        db.add(persistent)
        return Response(success=True, message="", data=None)

@app.delete("/api/v3/reference/delete")
async def delete_reference_audio(name: str, db: Annotated[AsyncSession, Depends(get_db)]):
    async with db.begin():
        result: Result[Tuple[PersistentReferenceAudio]] = await db.execute(select(PersistentReferenceAudio).where(PersistentReferenceAudio.name == name))
        audio = result.scalar_one_or_none()
        if audio is None:
            return JSONResponse(status_code=422, content=Response(success=False, message="Unknown reference audio name", data=None).model_dump(mode="json"))
        await db.delete(audio)
        return Response(success=True, message="", data=None)

@app.get("/api/v3/reference/list")
async def get_reference_audios(limit: int = 20, offset: int = 0, db: AsyncSession = Depends(get_db)):
    async with db.begin():
        if offset < 0:
            return JSONResponse(status_code=422, content=Response(success=False, message="Offset should be positive integer", data=None).model_dump(mode="json"))
        if limit <= 0 and limit != -1:
            return JSONResponse(status_code=422, content=Response(success=False, message="Limit should be -1 or positive integer", data=None).model_dump(mode="json"))
        results: Result[Tuple[PersistentReferenceAudio]]
        if limit == -1:
            results = await db.execute(select(PersistentReferenceAudio).order_by(PersistentReferenceAudio.name).offset(offset))
        else:
            results = await db.execute(select(PersistentReferenceAudio).order_by(PersistentReferenceAudio.name).limit(limit).offset(offset))
        total = (await db.execute(select(func.count()).select_from(PersistentReferenceAudio))).scalar_one()
        references = []
        for persistent in results.scalars().all():
            model = ReferenceAudio(
                name=persistent.name,
                source=Source(
                    type=persistent.source_type,
                    content=persistent.source_content
                ),
                text=persistent.text,
                language=persistent.language,
                auxiliary=persistent.auxiliary
            )
            references.append(model)

        return Response(success=True, message="", data={
            "total": total,
            "limit": limit,
            "offset": offset,
            "list": references,
        })

@app.post("/api/v3/infer", status_code=202)
async def infer(request: Request, inferenceReq: InferenceRequest, db: Annotated[AsyncSession, Depends(get_db)]):
    async with db.begin():
        result: Result[Tuple[PersistentModel]] = await db.execute(select(PersistentModel).where(PersistentModel.name == inferenceReq.model))
        model = result.scalar_one_or_none()
        if model is None:
            return JSONResponse(status_code=422, content=Response(success=False, message="Unknown model name", data=None).model_dump(mode="json"))
        result2: Result[Tuple[PersistentReferenceAudio]] = await db.execute(select(PersistentReferenceAudio).where(PersistentReferenceAudio.name == inferenceReq.reference))
        audio = result2.scalar_one_or_none()
        if audio is None:
            return JSONResponse(status_code=422, content=Response(success=False, message="Unknown reference audio name", data=None).model_dump(mode="json"))
        if model.version == "v1":
            if audio.language not in v1_languages:
                return JSONResponse(status_code=422, content=Response(success=False, message="Unsupported language", data=None).model_dump(mode="json"))
            elif inferenceReq.text_language not in v1_languages:
                return JSONResponse(status_code=422, content=Response(success=False, message="Unsupported language", data=None).model_dump(mode="json"))
        else:
            if audio.language not in new_languages:
                return JSONResponse(status_code=422, content=Response(success=False, message="Unsupported language", data=None).model_dump(mode="json"))
            elif inferenceReq.text_language not in new_languages:
                return JSONResponse(status_code=422, content=Response(success=False, message="Unsupported language", data=None).model_dump(mode="json"))
        try:
            inference_id = await submit(request.app.state, inferenceReq, Model(
                name=model.name,
                bert_base_path=model.bert_base_path,
                cnhuhbert_base_path=model.cnhuhbert_base_path,
                t2s_weights_path=model.t2s_weights_path,
                vits_weights_path=model.vits_weights_path,
                version=model.version
            ), ReferenceAudio(
                name=audio.name,
                source=Source(
                    type=audio.source_type,
                    content=audio.source_content
                ),
                text=audio.text,
                language=audio.language,
                auxiliary=audio.auxiliary
            ))
            return Response(success=True, message="", data={"inference_id": inference_id})
        except QueueFull:
            return JSONResponse(status_code=503, content=Response(success=False, message="The pending inference queue is full", data=None).model_dump(mode="json"))

@app.get("/api/v3/infer/audio")
async def get_inference_audio(inference_id: str, chunk: int):
    if chunk < 1:
        return JSONResponse(status_code=422, content=Response(success=False, message="Chunk should be positive integer", data=None).model_dump(mode="json"))
    with inference.lock, inference.result_lock:
        task = inference.inferences.get(inference_id)
        if task is None:
            return error_response(404, "Unknown inference")

        if not task.request.streaming and task.status.status != "completed":
            return HTTPResponse(status_code=204)

        results = inference.inference_result.get(inference_id, [])

        if chunk > task.status.chunks or chunk > len(results):
            return HTTPResponse(status_code=204)

        result = results[chunk - 1]
        sr, audio = result.sr, result.audio

    wav_bytes = encode_wav(audio, sr)
    return HTTPResponse(content=wav_bytes, media_type="audio/wav")

@app.get("/api/v3/infer/status")
async def get_inference_status(inference_id: str):
    with inference.lock:
        task = inference.inferences.get(inference_id)
        if task is None:
            return error_response(404, "Unknown inference")
        return Response(success=True, message="", data=task.status)

@app.get("/api/v3/infer/request")
async def get_inference_request(inference_id: str):
    with inference.lock:
        task = inference.inferences.get(inference_id)
        if task is None:
            return error_response(404, "Unknown inference")
        return Response(success=True, message="", data=task.request)

@app.get("/api/v3/infer/list")
async def get_inference_list(limit: int = 20, offset: int = 0):
    if offset < 0:
        return JSONResponse(status_code=422, content=Response(success=False, message="Offset should be positive integer", data=None).model_dump(mode="json"))
    if limit <= 0 and limit != -1:
        return JSONResponse(status_code=422, content=Response(success=False, message="Limit should be -1 or positive integer", data=None).model_dump(mode="json"))
    with inference.lock:
        ids = list(inference.inferences.keys())
    total = len(ids)
    items = ids[offset:] if limit == -1 else ids[offset:offset + limit]
    return Response(success=True, message="", data={
        "total": total,
        "limit": limit,
        "offset": offset,
        "list": items,
    })

def encode_wav(audio: np.ndarray, sr: int) -> bytes:
    if audio.ndim != 1 or audio.dtype != np.int16:
        raise ValueError("Expected mono int16 PCM audio")

    with BytesIO() as buffer:
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sr)
            wav.writeframes(audio.astype("<i2", copy=False).tobytes())

        return buffer.getvalue()