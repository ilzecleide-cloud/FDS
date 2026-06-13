"""
VORTEX PHOTOS V5+ — database.py
Persistência assíncrona com aiosqlite, WAL mode, integridade referencial.
"""

import aiosqlite
import asyncio
import logging
from pathlib import Path

DB_PATH = "vortex.db"
logger = logging.getLogger("vortex.database")


class Database:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self._conn = await aiosqlite.connect(
            self.db_path,
            timeout=20.0,
        )
        self._conn.row_factory = aiosqlite.Row
        await self._configure()
        await self._create_tables()
        await self._create_indexes()
        logger.info("Database connected and initialized.")

    async def _configure(self) -> None:
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA synchronous=NORMAL;")
        await self._conn.execute("PRAGMA foreign_keys=ON;")
        await self._conn.execute("PRAGMA cache_size=-32000;")
        await self._conn.commit()

    async def _create_tables(self) -> None:
        await self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                name            TEXT    NOT NULL,
                role            TEXT    NOT NULL CHECK(role IN ('photographer','client')),
                balance         REAL    NOT NULL DEFAULT 0.0
            );

            CREATE TABLE IF NOT EXISTS events (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                name            TEXT    NOT NULL,
                date            TEXT    NOT NULL,
                location        TEXT    NOT NULL,
                photographer_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS photos (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id            INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
                original_path       TEXT    NOT NULL,
                watermarked_path    TEXT    NOT NULL,
                face_path           TEXT,
                face_embedding      BLOB,
                price               REAL    NOT NULL DEFAULT 19.90,
                bib_number          TEXT,
                photo_time          TEXT
            );

            CREATE TABLE IF NOT EXISTS coupons (
                code                TEXT    PRIMARY KEY,
                discount_percentage REAL    NOT NULL CHECK(discount_percentage > 0 AND discount_percentage <= 100),
                max_uses            INTEGER NOT NULL DEFAULT 1,
                used_count          INTEGER NOT NULL DEFAULT 0,
                expires_at          INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS transactions (
                id              TEXT    PRIMARY KEY,
                client_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
                photo_ids       TEXT    NOT NULL,
                amount_original REAL    NOT NULL,
                amount_final    REAL    NOT NULL,
                coupon_code     TEXT    REFERENCES coupons(code) ON DELETE SET NULL,
                status          TEXT    NOT NULL DEFAULT 'PENDING'
                                    CHECK(status IN ('PENDING','APPROVED','EXPIRED')),
                created_at      INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS withdrawals (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                photographer_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                amount          REAL    NOT NULL,
                pix_key         TEXT    NOT NULL,
                status          TEXT    NOT NULL DEFAULT 'PENDING'
                                    CHECK(status IN ('PENDING','COMPLETED')),
                requested_at    INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS reviews (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id    INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
                client_name TEXT    NOT NULL,
                rating      INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5),
                comment     TEXT,
                created_at  INTEGER NOT NULL
            );
        """)
        await self._conn.commit()

    async def _create_indexes(self) -> None:
        await self._conn.executescript("""
            CREATE INDEX IF NOT EXISTS idx_photos_event_id   ON photos(event_id);
            CREATE INDEX IF NOT EXISTS idx_photos_bib_number ON photos(bib_number);
            CREATE INDEX IF NOT EXISTS idx_events_photographer ON events(photographer_id);
            CREATE INDEX IF NOT EXISTS idx_transactions_client ON transactions(client_id);
            CREATE INDEX IF NOT EXISTS idx_transactions_status ON transactions(status);
            CREATE INDEX IF NOT EXISTS idx_withdrawals_photographer ON withdrawals(photographer_id);
        """)
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn:
            await self._conn.close()
            self._conn = None
            logger.info("Database connection closed.")

    # ------------------------------------------------------------------ #
    #  USERS                                                               #
    # ------------------------------------------------------------------ #

    async def create_user(self, name: str, role: str, balance: float = 0.0) -> int:
        async with self._conn.execute(
            "INSERT INTO users (name, role, balance) VALUES (?, ?, ?)",
            (name, role, balance),
        ) as cur:
            await self._conn.commit()
            return cur.lastrowid

    async def get_user(self, user_id: int) -> aiosqlite.Row | None:
        async with self._conn.execute(
            "SELECT * FROM users WHERE id = ?", (user_id,)
        ) as cur:
            return await cur.fetchone()

    async def update_balance(self, user_id: int, delta: float) -> None:
        await self._conn.execute(
            "UPDATE users SET balance = balance + ? WHERE id = ?",
            (delta, user_id),
        )
        await self._conn.commit()

    async def get_balance(self, user_id: int) -> float:
        async with self._conn.execute(
            "SELECT balance FROM users WHERE id = ?", (user_id,)
        ) as cur:
            row = await cur.fetchone()
            return row["balance"] if row else 0.0

    # ------------------------------------------------------------------ #
    #  EVENTS                                                              #
    # ------------------------------------------------------------------ #

    async def create_event(
        self, name: str, date: str, location: str, photographer_id: int
    ) -> int:
        async with self._conn.execute(
            "INSERT INTO events (name, date, location, photographer_id) VALUES (?, ?, ?, ?)",
            (name, date, location, photographer_id),
        ) as cur:
            await self._conn.commit()
            return cur.lastrowid

    async def list_events(self) -> list[aiosqlite.Row]:
        async with self._conn.execute(
            "SELECT e.*, u.name AS photographer_name FROM events e "
            "JOIN users u ON e.photographer_id = u.id ORDER BY e.date DESC"
        ) as cur:
            return await cur.fetchall()

    async def get_event(self, event_id: int) -> aiosqlite.Row | None:
        async with self._conn.execute(
            "SELECT * FROM events WHERE id = ?", (event_id,)
        ) as cur:
            return await cur.fetchone()

    # ------------------------------------------------------------------ #
    #  PHOTOS                                                              #
    # ------------------------------------------------------------------ #

    async def create_photo(
        self,
        event_id: int,
        original_path: str,
        watermarked_path: str,
        face_path: str | None,
        face_embedding: bytes | None,
        price: float,
        bib_number: str | None,
        photo_time: str | None,
    ) -> int:
        async with self._conn.execute(
            """INSERT INTO photos
               (event_id, original_path, watermarked_path, face_path,
                face_embedding, price, bib_number, photo_time)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event_id,
                original_path,
                watermarked_path,
                face_path,
                face_embedding,
                price,
                bib_number,
                photo_time,
            ),
        ) as cur:
            await self._conn.commit()
            return cur.lastrowid

    async def get_photo(self, photo_id: int) -> aiosqlite.Row | None:
        async with self._conn.execute(
            "SELECT * FROM photos WHERE id = ?", (photo_id,)
        ) as cur:
            return await cur.fetchone()

    async def list_photos_by_event(self, event_id: int) -> list[aiosqlite.Row]:
        async with self._conn.execute(
            "SELECT * FROM photos WHERE event_id = ? ORDER BY id",
            (event_id,),
        ) as cur:
            return await cur.fetchall()

    async def list_photos_with_embeddings(self, event_id: int) -> list[aiosqlite.Row]:
        async with self._conn.execute(
            "SELECT id, face_embedding, watermarked_path FROM photos "
            "WHERE event_id = ? AND face_embedding IS NOT NULL",
            (event_id,),
        ) as cur:
            return await cur.fetchall()

    async def list_photos_by_bib(
        self, event_id: int, bib_number: str
    ) -> list[aiosqlite.Row]:
        async with self._conn.execute(
            "SELECT * FROM photos WHERE event_id = ? AND bib_number = ?",
            (event_id, bib_number),
        ) as cur:
            return await cur.fetchall()

    async def get_photos_by_ids(self, photo_ids: list[int]) -> list[aiosqlite.Row]:
        placeholders = ",".join("?" for _ in photo_ids)
        async with self._conn.execute(
            f"SELECT * FROM photos WHERE id IN ({placeholders})", photo_ids
        ) as cur:
            return await cur.fetchall()

    # ------------------------------------------------------------------ #
    #  COUPONS                                                             #
    # ------------------------------------------------------------------ #

    async def create_coupon(
        self,
        code: str,
        discount_percentage: float,
        max_uses: int,
        expires_at: int,
    ) -> None:
        await self._conn.execute(
            """INSERT OR REPLACE INTO coupons
               (code, discount_percentage, max_uses, used_count, expires_at)
               VALUES (?, ?, ?, 0, ?)""",
            (code, discount_percentage, max_uses, expires_at),
        )
        await self._conn.commit()

    async def get_coupon(self, code: str) -> aiosqlite.Row | None:
        async with self._conn.execute(
            "SELECT * FROM coupons WHERE code = ?", (code,)
        ) as cur:
            return await cur.fetchone()

    async def increment_coupon_use(self, code: str) -> None:
        await self._conn.execute(
            "UPDATE coupons SET used_count = used_count + 1 WHERE code = ?",
            (code,),
        )
        await self._conn.commit()

    # ------------------------------------------------------------------ #
    #  TRANSACTIONS                                                        #
    # ------------------------------------------------------------------ #

    async def create_transaction(
        self,
        txid: str,
        client_id: int,
        photo_ids: str,
        amount_original: float,
        amount_final: float,
        coupon_code: str | None,
        created_at: int,
    ) -> None:
        await self._conn.execute(
            """INSERT INTO transactions
               (id, client_id, photo_ids, amount_original, amount_final,
                coupon_code, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, 'PENDING', ?)""",
            (
                txid,
                client_id,
                photo_ids,
                amount_original,
                amount_final,
                coupon_code,
                created_at,
            ),
        )
        await self._conn.commit()

    async def get_transaction(self, txid: str) -> aiosqlite.Row | None:
        async with self._conn.execute(
            "SELECT * FROM transactions WHERE id = ?", (txid,)
        ) as cur:
            return await cur.fetchone()

    async def approve_transaction(self, txid: str) -> aiosqlite.Row | None:
        async with self._conn.execute(
            "SELECT * FROM transactions WHERE id = ? AND status = 'PENDING'",
            (txid,),
        ) as cur:
            tx = await cur.fetchone()
        if not tx:
            return None
        await self._conn.execute(
            "UPDATE transactions SET status = 'APPROVED' WHERE id = ?",
            (txid,),
        )
        await self._conn.commit()
        return tx

    async def list_transactions_by_event(
        self, event_id: int
    ) -> list[aiosqlite.Row]:
        async with self._conn.execute(
            """SELECT t.* FROM transactions t
               JOIN photos p ON instr(','||t.photo_ids||',', ','||p.id||',') > 0
               WHERE p.event_id = ? AND t.status = 'APPROVED'
               GROUP BY t.id""",
            (event_id,),
        ) as cur:
            return await cur.fetchall()

    # ------------------------------------------------------------------ #
    #  WITHDRAWALS                                                         #
    # ------------------------------------------------------------------ #

    async def create_withdrawal(
        self,
        photographer_id: int,
        amount: float,
        pix_key: str,
        requested_at: int,
    ) -> int:
        async with self._conn.execute(
            """INSERT INTO withdrawals
               (photographer_id, amount, pix_key, status, requested_at)
               VALUES (?, ?, ?, 'PENDING', ?)""",
            (photographer_id, amount, pix_key, requested_at),
        ) as cur:
            await self._conn.commit()
            return cur.lastrowid

    async def list_withdrawals(self, photographer_id: int) -> list[aiosqlite.Row]:
        async with self._conn.execute(
            "SELECT * FROM withdrawals WHERE photographer_id = ? ORDER BY requested_at DESC",
            (photographer_id,),
        ) as cur:
            return await cur.fetchall()

    # ------------------------------------------------------------------ #
    #  REVIEWS                                                             #
    # ------------------------------------------------------------------ #

    async def create_review(
        self,
        event_id: int,
        client_name: str,
        rating: int,
        comment: str | None,
        created_at: int,
    ) -> int:
        async with self._conn.execute(
            """INSERT INTO reviews
               (event_id, client_name, rating, comment, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (event_id, client_name, rating, comment, created_at),
        ) as cur:
            await self._conn.commit()
            return cur.lastrowid

    async def list_reviews(self, event_id: int) -> list[aiosqlite.Row]:
        async with self._conn.execute(
            "SELECT * FROM reviews WHERE event_id = ? ORDER BY created_at DESC",
            (event_id,),
        ) as cur:
            return await cur.fetchall()

    # ------------------------------------------------------------------ #
    #  ANALYTICS / DASHBOARD                                               #
    # ------------------------------------------------------------------ #

    async def get_photographer_dashboard(self, photographer_id: int) -> dict:
        """
        Retorna dados reais agregados do banco para o dashboard do fotógrafo.
        Faturamento semanal consolidado usando strftime — zero mock data.
        """
        # Saldo atual
        balance = await self.get_balance(photographer_id)

        # Vendas por dia nos últimos 30 dias
        async with self._conn.execute(
            """
            SELECT
                strftime('%Y-%m-%d', datetime(t.created_at, 'unixepoch')) AS day,
                COUNT(t.id)       AS total_sales,
                SUM(t.amount_final * 0.90) AS revenue
            FROM transactions t
            JOIN photos p ON instr(','||t.photo_ids||',', ','||p.id||',') > 0
            JOIN events e ON p.event_id = e.id
            WHERE e.photographer_id = ?
              AND t.status = 'APPROVED'
              AND t.created_at >= strftime('%s','now','-30 days')
            GROUP BY day
            ORDER BY day ASC
            """,
            (photographer_id,),
        ) as cur:
            rows = await cur.fetchall()

        daily = [
            {
                "day": r["day"],
                "total_sales": r["total_sales"],
                "revenue": round(r["revenue"] or 0.0, 2),
            }
            for r in rows
        ]

        # Total de fotos no período
        async with self._conn.execute(
            """
            SELECT COUNT(p.id) AS total_photos
            FROM photos p
            JOIN events e ON p.event_id = e.id
            WHERE e.photographer_id = ?
            """,
            (photographer_id,),
        ) as cur:
            row = await cur.fetchone()
        total_photos = row["total_photos"] if row else 0

        # Total aprovado all-time
        async with self._conn.execute(
            """
            SELECT COALESCE(SUM(t.amount_final * 0.90), 0) AS total_earned
            FROM transactions t
            JOIN photos p ON instr(','||t.photo_ids||',', ','||p.id||',') > 0
            JOIN events e ON p.event_id = e.id
            WHERE e.photographer_id = ? AND t.status = 'APPROVED'
            """,
            (photographer_id,),
        ) as cur:
            row = await cur.fetchone()
        total_earned = round(row["total_earned"] if row else 0.0, 2)

        # Saques
        withdrawals = await self.list_withdrawals(photographer_id)
        withdrawals_list = [dict(w) for w in withdrawals]

        return {
            "balance": round(balance, 2),
            "total_earned": total_earned,
            "total_photos": total_photos,
            "daily_revenue": daily,
            "withdrawals": withdrawals_list,
        }

    async def get_event_stats(self, event_id: int) -> dict:
        async with self._conn.execute(
            """
            SELECT
                COUNT(p.id) AS total_photos,
                COUNT(CASE WHEN p.bib_number IS NOT NULL THEN 1 END) AS with_bib,
                COUNT(CASE WHEN p.face_embedding IS NOT NULL THEN 1 END) AS with_face
            FROM photos p WHERE p.event_id = ?
            """,
            (event_id,),
        ) as cur:
            row = await cur.fetchone()
        return dict(row) if row else {}

    # ------------------------------------------------------------------ #
    #  SEED DATA                                                           #
    # ------------------------------------------------------------------ #

    async def seed_demo_data(self) -> dict:
        """Cria usuários e coupon de demonstração se não existirem."""
        async with self._conn.execute(
            "SELECT id FROM users WHERE name = 'Demo Fotógrafo' LIMIT 1"
        ) as cur:
            row = await cur.fetchone()
        if row:
            photographer_id = row["id"]
            async with self._conn.execute(
                "SELECT id FROM users WHERE name = 'Demo Cliente' LIMIT 1"
            ) as cur:
                r2 = await cur.fetchone()
            client_id = r2["id"] if r2 else await self.create_user("Demo Cliente", "client")
            return {"photographer_id": photographer_id, "client_id": client_id}

        photographer_id = await self.create_user("Demo Fotógrafo", "photographer", 0.0)
        client_id = await self.create_user("Demo Cliente", "client", 0.0)

        import time
        expires = int(time.time()) + 30 * 24 * 3600  # 30 dias
        await self.create_coupon("VORTEX10", 10.0, 100, expires)
        await self.create_coupon("SPORT20", 20.0, 50, expires)

        logger.info(
            "Demo data seeded: photographer=%d client=%d",
            photographer_id,
            client_id,
        )
        return {"photographer_id": photographer_id, "client_id": client_id}
