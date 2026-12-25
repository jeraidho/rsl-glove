from collections.abc import Iterator
from sqlite3 import Connection

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import ConnectionPoolEntry

from app.config import settings

engine = create_engine(settings.database_url, pool_pre_ping=True)


@event.listens_for(engine, "connect")
def enable_foreign_keys(
    connection: Connection, connection_record: ConnectionPoolEntry
) -> None:
    connection.execute("PRAGMA foreign_keys=ON").close()


SessionFactory = sessionmaker(bind=engine)


def get_db() -> Iterator[Session]:
    with SessionFactory() as session:
        yield session
