from sqlalchemy import create_engine, Column, Integer, String, Boolean, Float, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
import os
from datetime import datetime

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://algouser:algopassword@localhost:5432/algodb")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    binance_api_key = Column(String, nullable=True)
    binance_secret_key = Column(String, nullable=True)
    is_simulation = Column(Boolean, default=True)
    bid_amount = Column(Float, default=100.0)
    target_symbol = Column(String, nullable=True)
    sim_balance = Column(Float, default=1000.0)
    real_balance = Column(Float, default=0.0)

class UserPair(Base):
    __tablename__ = "user_pairs"
    user_id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, primary_key=True)
    active = Column(Boolean, default=True, nullable=False)

class Trade(Base):
    __tablename__ = "trades"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, index=True)
    symbol = Column(String)
    side = Column(String) # LONG / SHORT
    entry_price = Column(Float)
    exit_price = Column(Float, nullable=True)
    sl = Column(Float, nullable=True)
    tp = Column(Float, nullable=True)
    status = Column(String) # OPEN / WON / LOST
    is_simulation = Column(Boolean, default=True, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    closed_at = Column(DateTime, nullable=True)

Base.metadata.create_all(bind=engine)

# Lightweight migrations for columns added after first deploy.
with engine.begin() as _conn:
    from sqlalchemy import text as _text
    _conn.execute(_text(
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS bank_balance DOUBLE PRECISION DEFAULT 1000"
    ))
    _conn.execute(_text(
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS sim_balance DOUBLE PRECISION DEFAULT 1000"
    ))
    _conn.execute(_text(
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS real_balance DOUBLE PRECISION DEFAULT 0"
    ))
    # Migrate legacy bank_balance value into sim_balance once.
    _conn.execute(_text(
        "UPDATE users SET sim_balance = bank_balance "
        "WHERE sim_balance IS NULL OR sim_balance = 1000"
    ))
    _conn.execute(_text(
        "ALTER TABLE trades ADD COLUMN IF NOT EXISTS is_simulation BOOLEAN DEFAULT TRUE NOT NULL"
    ))
    _conn.execute(_text(
        "ALTER TABLE trades ADD COLUMN IF NOT EXISTS sl DOUBLE PRECISION"
    ))
    _conn.execute(_text(
        "ALTER TABLE trades ADD COLUMN IF NOT EXISTS tp DOUBLE PRECISION"
    ))
    _conn.execute(_text(
        "ALTER TABLE trades ADD COLUMN IF NOT EXISTS closed_at TIMESTAMP"
    ))

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
