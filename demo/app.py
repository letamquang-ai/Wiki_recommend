from contextlib import asynccontextmanager
import logging
from .service import canonical
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, field_validator
from .service import ROOT, Service, DemoError


@asynccontextmanager
async def lifespan(app):
    try:
        app.state.service = Service()
        app.state.failure = None
    except Exception:
        logging.exception("Unable to load Wikipedia dataset")
        app.state.service = None
        app.state.failure = "Model or text data could not be loaded. Check server logs and file paths."
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "demo/static"), name="static")


@app.exception_handler(DemoError)
async def demo_error(request, exc):
    return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse({"error": {"code": "invalid_input", "message": "Check the article, history and temperature values."}}, status_code=422)


def service():
    if app.state.service is None:
        raise DemoError("model_not_ready", app.state.failure, 503)
    return app.state.service


class ArticleInput(BaseModel):
    input: str = Field(min_length=1, max_length=500)


class NextInput(BaseModel):
    history: list[str] = Field(min_length=1, max_length=50)
    temperature: float = Field(default=0.2, ge=0, le=1, allow_inf_nan=False)
    method: str = "tfidf"


@app.get("/")
def index():
    return FileResponse(ROOT / "demo/static/index.html")


@app.get("/api/health")
def health():
    s = app.state.service
    return {"ready": s is not None, "article_count": len(s.urls) if s else 0,
            "methods": ["tfidf"] if s else [], "message": app.state.failure}


@app.get("/api/examples")
def examples():
    s = service()
    titles = ["Eris (dwarf planet)", "Apollo 11", "Super Mario Galaxy",
              "Mozart in Italy", "Blue whale", "Phan Đình Phùng"]
    choices = [canonical("https://en.wikipedia.org/wiki/" + title) for title in titles]
    urls = list(dict.fromkeys([u for u in choices if u in s.index] + s.urls[:6]))
    return [s.result(u, "", "dataset") for u in urls[:6]]


@app.post("/api/article")
def article(body: ArticleInput):
    return {"article": service().article(body.input)}


@app.post("/api/next")
def next_article(body: NextInput):
    return service().next(body.history, body.temperature, body.method)
