import os
import shutil
import tempfile
import zipfile
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Request, Form, UploadFile, File, BackgroundTasks
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from sqlalchemy.orm import joinedload

from database import (
    SessionLocal, engine, Base,
    User, RAGConfig, UserCollection, ChatMessage,
)
from auth import verify_password, hash_password, create_access_token, decode_token
import rag_wrapper

# ── Bootstrap ─────────────────────────────────────────────────────────────────

os.makedirs("data", exist_ok=True)
Base.metadata.create_all(bind=engine)

app = FastAPI(title="RAG Pipeline WebUI")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

executor = ThreadPoolExecutor(max_workers=4)


# ── Helpers ────────────────────────────────────────────────────────────────────

def get_current_user(request: Request) -> Optional[User]:
    token = request.cookies.get("access_token")
    if not token:
        return None
    payload = decode_token(token)
    if not payload:
        return None
    db = SessionLocal()
    try:
        return (
            db.query(User)
            .options(joinedload(User.rag_config), joinedload(User.collection))
            .filter(User.username == payload.get("sub"))
            .first()
        )
    finally:
        db.close()


def next_step(user: User) -> str:
    if not user.is_approved:
        return "/pending"
    if not user.rag_config:
        return "/setup/config"
    if not user.collection:
        return "/setup/collection"
    return "/chat"


def cfg_dict(cfg: RAGConfig) -> dict:
    return {
        "llm_model": cfg.llm_model,
        "openai_api_key": cfg.openai_api_key,
        "openai_api_base": cfg.openai_api_base,
        "chroma_host": cfg.chroma_host,
        "chroma_port": cfg.chroma_port,
        "chroma_api_key": cfg.chroma_api_key,
        "batch_size": cfg.batch_size,
        "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap,
        "score_threshold": cfg.score_threshold,
    }


def ensure_session(user: User) -> rag_wrapper.RAGpipeline:
    """Return existing session or rebuild it from saved config."""
    session = rag_wrapper.get_session(user.id)
    if session is None and user.rag_config:
        session = rag_wrapper.create_session(user.id, cfg_dict(user.rag_config))
    return session


# ── Startup ────────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    admin_username = os.environ.get("ADMIN_USERNAME", "admin")
    admin_password = os.environ.get("ADMIN_PASSWORD", "admin123")
    db = SessionLocal()
    try:
        if not db.query(User).filter(User.username == admin_username).first():
            db.add(User(
                username=admin_username,
                email="admin@ragpipeline.local",
                password_hash=hash_password(admin_password),
                is_admin=True,
                is_approved=True,
            ))
            db.commit()
    finally:
        db.close()


# ── Page routes ────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse("/login", 302)
    return RedirectResponse(next_step(user), 302)


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse(request, "login.html")


@app.get("/signup", response_class=HTMLResponse)
async def signup_page(request: Request):
    return templates.TemplateResponse(request, "signup.html")


@app.get("/pending", response_class=HTMLResponse)
async def pending_page(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse("/login", 302)
    if user.is_approved:
        return RedirectResponse(next_step(user), 302)
    return templates.TemplateResponse(request, "pending.html", {"username": user.username})


@app.get("/setup/config", response_class=HTMLResponse)
async def setup_config_page(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse("/login", 302)
    if not user.is_approved:
        return RedirectResponse("/pending", 302)
    existing = {}
    if user.rag_config:
        existing = cfg_dict(user.rag_config)
    return templates.TemplateResponse(request, "setup_config.html", {
        "username": user.username,
        "existing": existing,
    })


@app.get("/setup/collection", response_class=HTMLResponse)
async def setup_collection_page(request: Request):
    user = get_current_user(request)
    if not user or not user.is_approved:
        return RedirectResponse("/login", 302)
    if not user.rag_config:
        return RedirectResponse("/setup/config", 302)
    return templates.TemplateResponse(request, "setup_collection.html", {
        "username": user.username,
    })


@app.get("/setup/upload", response_class=HTMLResponse)
async def setup_upload_page(request: Request):
    user = get_current_user(request)
    if not user or not user.is_approved:
        return RedirectResponse("/login", 302)
    if not user.rag_config or not user.collection:
        return RedirectResponse(next_step(user), 302)
    return templates.TemplateResponse(request, "setup_upload.html", {
        "username": user.username,
        "collection_name": user.collection.collection_name,
        "initial_setup": True,
    })


@app.get("/chat", response_class=HTMLResponse)
async def chat_page(request: Request):
    user = get_current_user(request)
    if not user or not user.is_approved:
        return RedirectResponse("/login", 302)
    if not user.rag_config or not user.collection:
        return RedirectResponse(next_step(user), 302)

    db = SessionLocal()
    try:
        messages = (
            db.query(ChatMessage)
            .filter(ChatMessage.user_id == user.id)
            .order_by(ChatMessage.created_at)
            .all()
        )
        return templates.TemplateResponse(request, "chat.html", {
            "username": user.username,
            "collection_name": user.collection.collection_name,
            "messages": messages,
            "is_admin": user.is_admin,
        })
    finally:
        db.close()


@app.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request):
    user = get_current_user(request)
    if not user or not user.is_admin:
        return RedirectResponse("/login", 302)
    db = SessionLocal()
    try:
        users = (
            db.query(User)
            .filter(User.is_admin == False)
            .order_by(User.created_at.desc())
            .all()
        )
        return templates.TemplateResponse(request, "admin.html", {
            "username": user.username,
            "users": users,
        })
    finally:
        db.close()


# ── Auth API ───────────────────────────────────────────────────────────────────

@app.post("/api/auth/signup")
async def signup(
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
):
    db = SessionLocal()
    try:
        if db.query(User).filter(User.username == username).first():
            return JSONResponse({"error": "Username already taken"}, 400)
        if db.query(User).filter(User.email == email).first():
            return JSONResponse({"error": "Email already registered"}, 400)
        db.add(User(
            username=username,
            email=email,
            password_hash=hash_password(password),
            is_admin=False,
            is_approved=False,
        ))
        db.commit()
        token = create_access_token({"sub": username})
        resp = JSONResponse({"redirect": "/pending"})
        resp.set_cookie("access_token", token, httponly=True, max_age=86400)
        return resp
    finally:
        db.close()


@app.post("/api/auth/login")
async def login(
    username: str = Form(...),
    password: str = Form(...),
):
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == username).first()
        if not user or not verify_password(password, user.password_hash):
            return JSONResponse({"error": "Invalid username or password"}, 401)
        token = create_access_token({"sub": username})
        resp = JSONResponse({"redirect": next_step(user)})
        resp.set_cookie("access_token", token, httponly=True, max_age=86400)
        return resp
    finally:
        db.close()


@app.post("/api/auth/logout")
async def logout():
    resp = RedirectResponse("/login", 302)
    resp.delete_cookie("access_token")
    return resp


# ── Admin API ──────────────────────────────────────────────────────────────────

@app.post("/api/admin/approve/{user_id}")
async def approve_user(user_id: int, request: Request):
    admin = get_current_user(request)
    if not admin or not admin.is_admin:
        return JSONResponse({"error": "Unauthorized"}, 403)
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            return JSONResponse({"error": "User not found"}, 404)
        user.is_approved = True
        db.commit()
        return JSONResponse({"success": True})
    finally:
        db.close()


@app.post("/api/admin/reject/{user_id}")
async def reject_user(user_id: int, request: Request):
    admin = get_current_user(request)
    if not admin or not admin.is_admin:
        return JSONResponse({"error": "Unauthorized"}, 403)
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            return JSONResponse({"error": "User not found"}, 404)
        rag_wrapper.remove_session(user.id)
        db.delete(user)
        db.commit()
        return JSONResponse({"success": True})
    finally:
        db.close()


# ── RAG API ────────────────────────────────────────────────────────────────────

@app.post("/api/rag/config")
async def save_rag_config(
    request: Request,
    llm_model: str = Form("openrouter/auto"),
    openai_api_key: str = Form(""),
    openai_api_base: str = Form("https://openrouter.ai/api/v1"),
    chroma_host: str = Form("chromadb"),
    chroma_port: int = Form(8000),
    chroma_api_key: str = Form(""),
    batch_size: int = Form(800),
    chunk_size: int = Form(1500),
    chunk_overlap: int = Form(300),
    score_threshold: float = Form(0.4),
):
    user = get_current_user(request)
    if not user or not user.is_approved:
        return JSONResponse({"error": "Unauthorized"}, 403)

    db = SessionLocal()
    try:
        cfg = db.query(RAGConfig).filter(RAGConfig.user_id == user.id).first()
        values = dict(
            llm_model=llm_model, openai_api_key=openai_api_key,
            openai_api_base=openai_api_base, chroma_host=chroma_host,
            chroma_port=chroma_port, chroma_api_key=chroma_api_key,
            batch_size=batch_size, chunk_size=chunk_size,
            chunk_overlap=chunk_overlap, score_threshold=score_threshold,
        )
        if cfg:
            for k, v in values.items():
                setattr(cfg, k, v)
        else:
            cfg = RAGConfig(user_id=user.id, **values)
            db.add(cfg)
        db.commit()
        db.refresh(cfg)

        # Invalidate old session so next request rebuilds with new config
        rag_wrapper.remove_session(user.id)
        try:
            rag_wrapper.create_session(user.id, cfg_dict(cfg))
        except Exception as e:
            return JSONResponse({"error": f"RAG init failed: {e}"}, 500)

        return JSONResponse({"redirect": "/setup/collection"})
    finally:
        db.close()


@app.get("/api/rag/collections")
async def get_collections(request: Request):
    user = get_current_user(request)
    if not user or not user.is_approved or not user.rag_config:
        return JSONResponse({"error": "Unauthorized"}, 403)

    session = ensure_session(user)
    if not session:
        return JSONResponse({"error": "RAG session not initialised"}, 500)
    try:
        loop = asyncio.get_event_loop()
        cols = await loop.run_in_executor(executor, session.get_all_collections)
        return JSONResponse({"collections": [c.name for c in cols]})
    except Exception as e:
        return JSONResponse({"error": str(e)}, 500)


@app.post("/api/rag/initialize")
async def initialize_collection(
    request: Request,
    collection_name: str = Form(...),
    is_new: str = Form("false"),
):
    user = get_current_user(request)
    if not user or not user.is_approved or not user.rag_config:
        return JSONResponse({"error": "Unauthorized"}, 403)

    new_collection = is_new.lower() == "true"
    session = ensure_session(user)
    if not session:
        return JSONResponse({"error": "RAG session not initialised"}, 500)

    try:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(executor, session.initialize_collection, collection_name)
        if not new_collection:
            rag_wrapper.setup_retriever(session)
    except Exception as e:
        return JSONResponse({"error": str(e)}, 500)

    db = SessionLocal()
    try:
        col = db.query(UserCollection).filter(UserCollection.user_id == user.id).first()
        if col:
            col.collection_name = collection_name
        else:
            db.add(UserCollection(user_id=user.id, collection_name=collection_name))
        db.commit()
    finally:
        db.close()

    redirect = "/setup/upload" if new_collection else "/chat"
    return JSONResponse({"redirect": redirect})


@app.post("/api/rag/upload")
async def upload_data(
    request: Request,
    upload_type: str = Form(...),
    files: List[UploadFile] = File(...),
):
    user = get_current_user(request)
    if not user or not user.is_approved or not user.rag_config or not user.collection:
        return JSONResponse({"error": "Unauthorized"}, 403)

    session = ensure_session(user)
    if not session:
        return JSONResponse({"error": "RAG session not initialised"}, 500)

    # Ensure collection is open (session may have been rebuilt without initialize_collection)
    if not hasattr(session.embedding_manager, "vector_store"):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            executor, session.initialize_collection, user.collection.collection_name
        )

    tmp_dir = tempfile.mkdtemp()
    try:
        for uf in files:
            dest = Path(tmp_dir) / uf.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                shutil.copyfileobj(uf.file, f)
            if uf.filename.endswith(".zip"):
                with zipfile.ZipFile(dest, "r") as z:
                    z.extractall(tmp_dir)
                dest.unlink()

        # WhatsApp expects a single file path; others expect a directory
        if upload_type.lower() == "whatsapp":
            all_files = [f for f in Path(tmp_dir).rglob("*") if f.is_file()]
            upload_path = str(all_files[0]) if all_files else tmp_dir
        else:
            upload_path = tmp_dir

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            executor,
            lambda: session.upload_data(upload=upload_path, upload_type=upload_type),
        )
        rag_wrapper.setup_retriever(session)
        return JSONResponse({"redirect": "/chat"})
    except Exception as e:
        return JSONResponse({"error": str(e)}, 500)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/rag/chat")
async def chat(
    request: Request,
    query: str = Form(...),
):
    user = get_current_user(request)
    if not user or not user.is_approved or not user.collection:
        return JSONResponse({"error": "Unauthorized"}, 403)

    session = ensure_session(user)
    if not session:
        return JSONResponse({"error": "RAG session not initialised"}, 500)

    # Rebuild retriever if missing (e.g. after server restart)
    if not hasattr(session, "retriever") or session.retriever is None:
        if not hasattr(session.embedding_manager, "vector_store"):
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                executor, session.initialize_collection, user.collection.collection_name
            )
        rag_wrapper.setup_retriever(session)

    db = SessionLocal()
    try:
        db.add(ChatMessage(user_id=user.id, role="user", content=query))
        db.commit()

        loop = asyncio.get_event_loop()
        try:
            answer = await loop.run_in_executor(
                executor, lambda: session.retrieve_answers(query)
            )
        except Exception as e:
            answer = f"Error retrieving answer: {e}"

        db.add(ChatMessage(user_id=user.id, role="assistant", content=answer))
        db.commit()
        return JSONResponse({"answer": answer})
    finally:
        db.close()


@app.post("/api/rag/clear_chat")
async def clear_chat(request: Request):
    user = get_current_user(request)
    if not user:
        return JSONResponse({"error": "Unauthorized"}, 403)
    db = SessionLocal()
    try:
        db.query(ChatMessage).filter(ChatMessage.user_id == user.id).delete()
        db.commit()
        return JSONResponse({"success": True})
    finally:
        db.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
