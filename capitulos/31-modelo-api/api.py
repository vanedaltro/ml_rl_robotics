"""FastAPI: processo de inferência, não de treinamento."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from modelo import Model, ROOT


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    valor: float
    idade_conta_dias: float
    dispositivo_novo: float
    distancia_km: float
    tentativas_ultima_hora: float
    fora_do_horario: float
    muda_pais: float


class Prediction(BaseModel):
    model_version: str
    preprocessing_version: str
    decision_version: str
    score: float
    threshold: float
    decision: Literal["review", "allow"]


def create_app(model_path=None):
    @asynccontextmanager
    async def lifespan(app):
        path = model_path or os.getenv("MODEL_PATH") or ROOT / "artifacts/fraud-v1.json"
        app.state.model = Model.load(Path(path))
        yield

    app = FastAPI(title="Antifraude didático", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Não devolve valores de transações ou detalhes internos ao chamador.
        return JSONResponse({"detail": "transação inválida"}, status_code=422)

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", **request.app.state.model.ids}

    @app.post("/predict/fraud", response_model=Prediction)
    async def predict(transaction: Transaction, request: Request):
        content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
        if content_type != "application/json" and not (content_type.startswith("application/") and content_type.endswith("+json")):
            raise HTTPException(422, "transação inválida")
        try:
            # Pydantic valida os tipos. O modelo valida o domínio e a aritmética.
            return request.app.state.model.predict(transaction.model_dump())
        except ValueError as exc:
            raise HTTPException(422, "transação inválida") from exc

    return app


app = create_app()
