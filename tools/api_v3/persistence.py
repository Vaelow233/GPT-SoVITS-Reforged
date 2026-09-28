from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy import String, MetaData, JSON
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

DATABASE_URL = "sqlite+aiosqlite:///./app.db"

class Base(DeclarativeBase):
    pass

class PersistentModel(Base):
    __tablename__ = "models"

    name: Mapped[str] = mapped_column(String(255), primary_key=True, unique=True, nullable=False)
    bert_base_path: Mapped[str] = mapped_column(String(255), nullable=False)
    cnhuhbert_base_path: Mapped[str] = mapped_column(String(255), nullable=False)
    t2s_weights_path: Mapped[str] = mapped_column(String(255), nullable=False)
    vits_weights_path: Mapped[str] = mapped_column(String(255), nullable=False)
    version: Mapped[str] = mapped_column(String(255), nullable=False)

class PersistentReferenceAudio(Base):
    __tablename__ = "reference_audios"

    name: Mapped[str] = mapped_column(String(255), primary_key=True, unique=True, nullable=False)
    source_type: Mapped[str] = mapped_column(String(255), nullable=False)
    source_content: Mapped[str] = mapped_column(String(255), nullable=False)
    text: Mapped[str] = mapped_column(String(255), nullable=False)
    language: Mapped[str] = mapped_column(String(255), nullable=False)
    auxiliary: Mapped[list[str]] = mapped_column(JSON, nullable=False)

engine = create_async_engine(
    DATABASE_URL,
    echo=True,
)

SessionLocal = async_sessionmaker(
    engine,
    expire_on_commit=False,
)

async def migrate():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with SessionLocal() as session:
        yield session
