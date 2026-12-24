from app.config import settings

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from collections.abc import Iterator

engine = create_engine(settings.database_url, pool_pre_ping=True)

SessionFactory = sessionmaker(bind=engine)


def get_db() -> Iterator[Session]:
    with SessionFactory() as session:
        yield session
