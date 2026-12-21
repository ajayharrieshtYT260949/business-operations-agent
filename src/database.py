
import os

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:YOUR_PASSWORD@localhost:5432/business_operations_agent",
)


def get_connection():
    return psycopg.connect(
        DATABASE_URL,
        row_factory=dict_row,
    )


def initialize_database():
    """Create the required tables and insert demonstration sales data."""

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sales (
                    id SERIAL PRIMARY KEY,
                    month VARCHAR(20) UNIQUE NOT NULL,
                    revenue NUMERIC(12, 2) NOT NULL
                );
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_facts (
                    id SERIAL PRIMARY KEY,
                    run_id VARCHAR(100) NOT NULL,
                    fact TEXT NOT NULL,
                    embedding JSONB NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

            cur.execute(
                """
                INSERT INTO sales (month, revenue)
                VALUES (%s, %s)
                ON CONFLICT (month) DO NOTHING;
                """,
                ("March", 482000),
            )

        conn.commit()


def get_sales_for_month(month: str):
    """Read sales using a parameterised, read-only query."""

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT month, revenue
                FROM sales
                WHERE LOWER(month) = LOWER(%s);
                """,
                (month,),
            )
            return cur.fetchone()
