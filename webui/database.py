import datetime
from sqlalchemy import Column, Integer, String, Boolean, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from sqlalchemy import create_engine

Base = declarative_base()
DATABASE_URL = "sqlite:///./data/rag_webui.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    password_hash = Column(String(200), nullable=False)
    is_admin = Column(Boolean, default=False)
    is_approved = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    rag_config = relationship("RAGConfig", back_populates="user", uselist=False, cascade="all, delete-orphan")
    collection = relationship("UserCollection", back_populates="user", uselist=False, cascade="all, delete-orphan")
    messages = relationship("ChatMessage", back_populates="user", cascade="all, delete-orphan")


class RAGConfig(Base):
    __tablename__ = "rag_configs"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    llm_model = Column(String(100), default="openrouter/auto")
    openai_api_key = Column(String(300), default="")
    openai_api_base = Column(String(200), default="https://openrouter.ai/api/v1")
    chroma_host = Column(String(100), default="chromadb")
    chroma_port = Column(Integer, default=8000)
    chroma_api_key = Column(String(300), default="")
    batch_size = Column(Integer, default=800)
    chunk_size = Column(Integer, default=1500)
    chunk_overlap = Column(Integer, default=300)
    score_threshold = Column(Float, default=0.4)

    user = relationship("User", back_populates="rag_config")


class UserCollection(Base):
    __tablename__ = "user_collections"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    collection_name = Column(String(200), nullable=False)

    user = relationship("User", back_populates="collection")


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"))
    role = Column(String(20))  # "user" or "assistant"
    content = Column(Text)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    user = relationship("User", back_populates="messages")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
