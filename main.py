"""
VORTEX PHOTOS V5+ — main.py
FastAPI, WebSockets, uploads em lote, checkout Pix EMV, download HMAC.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import struct
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from database import Database
from facial_engine import ImageProcessingEngine

# ── Configuração ──────────────────────────────────────────────────────────── #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("vortex.main")

HMAC_SECRET = os.getenv("VORTEX_HMAC_SECRET", "vortex-hmac-secret-change-in-production")
DOWNLOAD_TTL = 300  # 5 minutos em segundos
PHOTO_PRICE_DEFAULT = 19.90

STORAGE_DIR = Path("storage")
ORIGINALS_DIR = STORAGE_DIR / "originals"
WATERMARKED_DIR = STORAGE_DIR / "watermarked"
FACES_DIR = STORAGE_DIR / "faces"

for _d in (ORIGINALS_DIR, WATERMARKED_DIR, FACES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Instâncias globais ────────────────────────────────────────────────────── #
db = Database()
engine: ImageProcessingEngine | None = None
DEMO_IDS: dict = {}

# ── Gerenciador de WebSockets ─────────────────────────────────────────────── #


class ConnectionManager:
    """Gerencia conexões WebSocket mapeadas por TXID de pagamento."""

    def __init__(self) -> None:
        self._connections: dict[str, list[WebSocket]] = {}

    async def connect(self, txid: str, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.setdefault(txid, []).append(websocket)
        logger.info("WS conectado: txid=%s total=%d", txid, len(self._connections[txid]))

    def disconnect(self, txid: str, websocket: WebSocket) -> None:
        if txid in self._connections:
            try:
                self._connections[txid].remove(websocket)
            except ValueError:
                pass
            if not self._connections[txid]:
                del self._connections[txid]

    async def broadcast(self, txid: str, payload: dict) -> None:
        connections = list(self._connections.get(txid, []))
        dead: list[WebSocket] = []
        for ws in connections:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(txid, ws)


manager = ConnectionManager()


# ── Ciclo de vida ─────────────────────────────────────────────────────────── #


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, DEMO_IDS
    await db.connect()
    DEMO_IDS = await db.seed_demo_data()
    # Inicializar engine em thread para não bloquear o loop
    engine = await run_in_threadpool(ImageProcessingEngine)
    logger.info("VORTEX PHOTOS V5+ pronto. Demo IDs: %s", DEMO_IDS)
    yield
    await db.close()
    logger.info("Shutdown completo.")


# ── Aplicação ─────────────────────────────────────────────────────────────── #

app = FastAPI(
    title="VORTEX PHOTOS V5+",
    version="5.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="storage/watermarked"), name="static")


# ── Utilitários HMAC ─────────────────────────────────────────────────────── #


def _sign_download(photo_id: int, transaction_id: str, expires: int) -> str:
    """Gera assinatura HMAC-SHA256 para link de download temporário."""
    payload = f"{photo_id}:{transaction_id}:{expires}"
    return hmac.new(
        HMAC_SECRET.encode(),
        payload.encode(),
        hashlib.sha256,
    ).hexdigest()


def _verify_download(
    photo_id: int, transaction_id: str, expires: int, signature: str
) -> bool:
    expected = _sign_download(photo_id, transaction_id, expires)
    return hmac.compare_digest(expected, signature)


def _build_download_links(photo_ids: list[int], transaction_id: str) -> list[dict]:
    """Gera lista de links de download assinados com expiração de 5 minutos."""
    expires = int(time.time()) + DOWNLOAD_TTL
    links = []
    for pid in photo_ids:
        sig = _sign_download(pid, transaction_id, expires)
        links.append(
            {
                "photo_id": pid,
                "url": f"/download/{transaction_id}?photo_id={pid}&expires={expires}&sig={sig}",
                "expires_at": expires,
            }
        )
    return links


# ── CRC16 para Pix EMV ───────────────────────────────────────────────────── #


def _crc16_ccitt(data: str) -> str:
    """Calcula CRC16-CCITT real para payload Pix EMV (offline)."""
    crc = 0xFFFF
    for byte in data.encode("ascii"):
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = (crc << 1) ^ 0x1021
            else:
                crc <<= 1
            crc &= 0xFFFF
    return format(crc, "04X")


def _build_pix_payload(
    key: str,
    merchant_name: str,
    merchant_city: str,
    amount: float,
    txid: str,
    description: str,
) -> str:
    """
    Monta payload Pix EMV completo segundo especificação BACEN.
    Todos os campos calculados offline sem dependência de API externa.
    """

    def field(id_: str, value: str) -> str:
        return f"{id_}{len(value):02d}{value}"

    # 00 - Payload Format Indicator
    f00 = field("00", "01")

    # 01 - Point of Initiation Method (12 = única vez)
    f01 = field("01", "12")

    # 26 - Merchant Account Information
    gui = field("00", "br.gov.bcb.pix")
    chave = field("01", key)
    info = field("02", description[:25])
    f26_val = gui + chave + info
    f26 = field("26", f26_val)

    # 52 - Merchant Category Code
    f52 = field("52", "0000")

    # 53 - Transaction Currency (986 = BRL)
    f53 = field("53", "986")

    # 54 - Transaction Amount
    f54 = field("54", f"{amount:.2f}")

    # 58 - Country Code
    f58 = field("58", "BR")

    # 59 - Merchant Name (máx 25 chars)
    f59 = field("59", merchant_name[:25])

    # 60 - Merchant City (máx 15 chars)
    f60 = field("60", merchant_city[:15])

    # 62 - Additional Data Field (txid máx 25 chars)
    txid_trimmed = txid[:25]
    f62_val = field("05", txid_trimmed)
    f62 = field("62", f62_val)

    # 63 - CRC (calculado por último)
    payload_sem_crc = f00 + f01 + f26 + f52 + f53 + f54 + f58 + f59 + f60 + f62 + "6304"
    crc = _crc16_ccitt(payload_sem_crc)
    return payload_sem_crc + crc


# ── MODELOS PYDANTIC ─────────────────────────────────────────────────────── #


class EventCreate(BaseModel):
    name: str = Field(..., min_length=3)
    date: str
    location: str
    photographer_id: int


class CheckoutRequest(BaseModel):
    photo_ids: list[int] = Field(..., min_length=1)
    client_id: int
    coupon_code: str | None = None


class WebhookPixRequest(BaseModel):
    txid: str


class WithdrawalRequest(BaseModel):
    photographer_id: int
    amount: float = Field(..., gt=0)
    pix_key: str


class ReviewCreate(BaseModel):
    event_id: int
    client_name: str
    rating: int = Field(..., ge=1, le=5)
    comment: str | None = None


# ── ENDPOINTS: EVENTOS ───────────────────────────────────────────────────── #


@app.get("/events")
async def list_events():
    rows = await db.list_events()
    return [dict(r) for r in rows]


@app.post("/events", status_code=201)
async def create_event(body: EventCreate):
    user = await db.get_user(body.photographer_id)
    if not user or user["role"] != "photographer":
        raise HTTPException(400, "Fotógrafo não encontrado.")
    event_id = await db.create_event(
        body.name, body.date, body.location, body.photographer_id
    )
    return {"event_id": event_id, "message": "Evento criado com sucesso."}


@app.get("/events/{event_id}")
async def get_event(event_id: int):
    ev = await db.get_event(event_id)
    if not ev:
        raise HTTPException(404, "Evento não encontrado.")
    stats = await db.get_event_stats(event_id)
    reviews = await db.list_reviews(event_id)
    return {
        **dict(ev),
        "stats": stats,
        "reviews": [dict(r) for r in reviews],
    }


# ── ENDPOINT: UPLOAD EM LOTE ─────────────────────────────────────────────── #


@app.post("/upload")
async def upload_photos(
    event_id: Annotated[int, Form()],
    price: Annotated[float, Form()] = PHOTO_PRICE_DEFAULT,
    files: list[UploadFile] = File(...),
):
    ev = await db.get_event(event_id)
    if not ev:
        raise HTTPException(404, "Evento não encontrado.")

    async def _process_single(file: UploadFile) -> dict:
        contents = await file.read()
        ext = Path(file.filename or "photo.jpg").suffix.lower() or ".jpg"
        uid = uuid.uuid4().hex
        orig_path = str(ORIGINALS_DIR / f"{uid}{ext}")
        wm_path = str(WATERMARKED_DIR / f"wm_{uid}.jpg")
        face_path = str(FACES_DIR / f"face_{uid}.jpg")

        # Salvar original
        with open(orig_path, "wb") as f:
            f.write(contents)

        # ── Processar em threadpool (CPU-bound) ─────────────────── #
        wm_result = await run_in_threadpool(
            engine.apply_diagonal_watermark,
            orig_path,
            wm_path,
            "VORTEX PHOTOS",
        )
        face_out, emb_bytes = await run_in_threadpool(
            engine.extract_face_and_embedding,
            orig_path,
            face_path,
        )
        bib = await run_in_threadpool(
            engine.extract_bib_number_ocr,
            orig_path,
        )

        photo_time = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())

        photo_id = await db.create_photo(
            event_id=event_id,
            original_path=orig_path,
            watermarked_path=wm_result,
            face_path=face_out,
            face_embedding=emb_bytes,
            price=price,
            bib_number=bib,
            photo_time=photo_time,
        )

        return {
            "photo_id": photo_id,
            "filename": file.filename,
            "bib_number": bib,
            "has_face": face_out is not None,
            "watermarked_path": f"/static/{Path(wm_result).name}",
        }

    tasks = [_process_single(f) for f in files]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    processed = []
    errors = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            errors.append({"filename": files[i].filename, "error": str(r)})
        else:
            processed.append(r)

    return {
        "processed": processed,
        "errors": errors,
        "total": len(files),
        "success_count": len(processed),
    }


# ── ENDPOINT: BUSCA POR BIOMETRIA / BIB ──────────────────────────────────── #


@app.post("/photos/search")
async def search_photos(
    event_id: Annotated[int, Form()],
    bib_number: Annotated[str | None, Form()] = None,
    selfie: UploadFile | None = File(default=None),
):
    ev = await db.get_event(event_id)
    if not ev:
        raise HTTPException(404, "Evento não encontrado.")

    # ── Busca por número de peito ───────────────────────────────── #
    if bib_number:
        rows = await db.list_photos_by_bib(event_id, bib_number.strip())
        return {
            "method": "bib",
            "results": [
                {
                    "photo_id": r["id"],
                    "watermarked_path": f"/static/{Path(r['watermarked_path']).name}",
                    "bib_number": r["bib_number"],
                    "price": r["price"],
                    "photo_time": r["photo_time"],
                }
                for r in rows
            ],
        }

    # ── Busca por biometria facial ──────────────────────────────── #
    if not selfie:
        raise HTTPException(400, "Forneça selfie ou número de peito para busca.")

    selfie_bytes = await selfie.read()
    selfie_embedding = await run_in_threadpool(
        engine.extract_embedding_from_bytes, selfie_bytes
    )
    if not selfie_embedding:
        raise HTTPException(422, "Não foi possível detectar rosto na selfie.")

    candidates = await db.list_photos_with_embeddings(event_id)

    SIMILARITY_THRESHOLD = 60.0
    matches: list[dict] = []

    for row in candidates:
        stored_emb = row["face_embedding"]
        if not stored_emb:
            continue
        score = await run_in_threadpool(
            engine.compare_embeddings, selfie_embedding, stored_emb
        )
        if score >= SIMILARITY_THRESHOLD:
            photo = await db.get_photo(row["id"])
            matches.append(
                {
                    "photo_id": row["id"],
                    "similarity": score,
                    "watermarked_path": f"/static/{Path(row['watermarked_path']).name}",
                    "price": photo["price"] if photo else PHOTO_PRICE_DEFAULT,
                    "photo_time": photo["photo_time"] if photo else None,
                }
            )

    matches.sort(key=lambda x: x["similarity"], reverse=True)
    return {"method": "facial", "results": matches, "threshold": SIMILARITY_THRESHOLD}


# ── ENDPOINT: CHECKOUT PIX ───────────────────────────────────────────────── #


@app.post("/checkout/pix")
async def checkout_pix(body: CheckoutRequest):
    if not body.photo_ids:
        raise HTTPException(400, "Carrinho vazio.")

    # Buscar fotos e calcular total
    photos = await db.get_photos_by_ids(body.photo_ids)
    if len(photos) != len(body.photo_ids):
        raise HTTPException(404, "Uma ou mais fotos não encontradas.")

    total_original = sum(p["price"] for p in photos)

    # ── Desconto progressivo ────────────────────────────────────── #
    discount_pct = 0.0
    if len(body.photo_ids) >= 5:
        discount_pct = 20.0
    elif len(body.photo_ids) >= 3:
        discount_pct = 10.0

    # ── Validar cupom ──────────────────────────────────────────── #
    coupon_row = None
    coupon_discount = 0.0
    coupon_code_used = None
    if body.coupon_code:
        coupon_row = await db.get_coupon(body.coupon_code.upper())
        if not coupon_row:
            raise HTTPException(400, "Cupom inválido.")
        now = int(time.time())
        if coupon_row["expires_at"] < now:
            raise HTTPException(400, "Cupom expirado.")
        if coupon_row["used_count"] >= coupon_row["max_uses"]:
            raise HTTPException(400, "Cupom esgotado.")
        coupon_discount = coupon_row["discount_percentage"]
        coupon_code_used = body.coupon_code.upper()

    # Desconto final = maior entre desconto progressivo e cupom
    final_discount_pct = max(discount_pct, coupon_discount)
    total_final = round(total_original * (1 - final_discount_pct / 100.0), 2)

    # ── Gerar TXID e payload Pix EMV ──────────────────────────── #
    txid = uuid.uuid4().hex[:25].upper()
    pix_payload = _build_pix_payload(
        key="vortexphotos@pix.com",
        merchant_name="VORTEX PHOTOS",
        merchant_city="SAO PAULO",
        amount=total_final,
        txid=txid,
        description="Fotos Esportivas",
    )

    # Salvar transação como PENDING
    created_at = int(time.time())
    await db.create_transaction(
        txid=txid,
        client_id=body.client_id,
        photo_ids=",".join(str(i) for i in body.photo_ids),
        amount_original=total_original,
        amount_final=total_final,
        coupon_code=coupon_code_used,
        created_at=created_at,
    )

    # Incrementar uso do cupom
    if coupon_code_used:
        await db.increment_coupon_use(coupon_code_used)

    return {
        "txid": txid,
        "pix_payload": pix_payload,
        "amount_original": total_original,
        "amount_final": total_final,
        "discount_percentage": final_discount_pct,
        "coupon_applied": coupon_code_used,
        "photos_count": len(body.photo_ids),
        "ws_url": f"/ws/pix/{txid}",
    }


# ── ENDPOINT: WEBHOOK PIX ─────────────────────────────────────────────────── #


@app.post("/webhook/pix")
async def webhook_pix(body: WebhookPixRequest):
    tx = await db.approve_transaction(body.txid)
    if not tx:
        raise HTTPException(404, "Transação não encontrada ou já processada.")

    photo_ids_str: str = tx["photo_ids"]
    photo_ids = [int(i) for i in photo_ids_str.split(",") if i.strip()]

    # ── Rateio: 90% para o fotógrafo ───────────────────────────── #
    photos = await db.get_photos_by_ids(photo_ids)
    photographer_shares: dict[int, float] = {}
    for p in photos:
        ev = await db.get_event(p["event_id"])
        if ev:
            pid = ev["photographer_id"]
            photographer_shares[pid] = photographer_shares.get(pid, 0.0) + p["price"]

    amount_final: float = tx["amount_final"]
    for pg_id, share in photographer_shares.items():
        proportion = share / tx["amount_original"] if tx["amount_original"] > 0 else 1.0
        photographer_credit = round(amount_final * proportion * 0.90, 2)
        await db.update_balance(pg_id, photographer_credit)

    # ── Gerar links de download assinados ─────────────────────── #
    download_links = _build_download_links(photo_ids, body.txid)

    # ── Notificar via WebSocket ────────────────────────────────── #
    ws_payload = {
        "event": "PAYMENT_APPROVED",
        "txid": body.txid,
        "amount": amount_final,
        "download_links": download_links,
        "approved_at": int(time.time()),
    }
    await manager.broadcast(body.txid, ws_payload)

    return {
        "status": "APPROVED",
        "txid": body.txid,
        "download_links": download_links,
        "photographer_credits": photographer_shares,
    }


# ── ENDPOINT: DOWNLOAD COM HMAC ──────────────────────────────────────────── #


@app.get("/download/{transaction_id}")
async def download_photo(
    transaction_id: str,
    photo_id: int = Query(...),
    expires: int = Query(...),
    sig: str = Query(...),
):
    # ── Verificar expiração ──────────────────────────────────── #
    now = int(time.time())
    if now > expires:
        raise HTTPException(410, "Link de download expirado.")

    # ── Verificar assinatura HMAC ────────────────────────────── #
    if not _verify_download(photo_id, transaction_id, expires, sig):
        raise HTTPException(403, "Assinatura inválida.")

    # ── Verificar transação aprovada ─────────────────────────── #
    tx = await db.get_transaction(transaction_id)
    if not tx or tx["status"] != "APPROVED":
        raise HTTPException(403, "Transação não aprovada.")

    # ── Verificar que a foto pertence à transação ─────────────── #
    photo_ids_in_tx = [int(i) for i in tx["photo_ids"].split(",") if i.strip()]
    if photo_id not in photo_ids_in_tx:
        raise HTTPException(403, "Foto não pertence a esta transação.")

    # ── Servir arquivo original ───────────────────────────────── #
    photo = await db.get_photo(photo_id)
    if not photo:
        raise HTTPException(404, "Foto não encontrada.")

    orig_path = Path(photo["original_path"])
    if not orig_path.exists():
        raise HTTPException(404, "Arquivo original não encontrado no servidor.")

    return FileResponse(
        path=str(orig_path),
        media_type="image/jpeg",
        filename=f"vortex_photo_{photo_id}.jpg",
    )


# ── ENDPOINT: DASHBOARD DO FOTÓGRAFO ─────────────────────────────────────── #


@app.get("/photographer/dashboard/{photographer_id}")
async def photographer_dashboard(photographer_id: int):
    user = await db.get_user(photographer_id)
    if not user or user["role"] != "photographer":
        raise HTTPException(404, "Fotógrafo não encontrado.")

    dashboard = await db.get_photographer_dashboard(photographer_id)
    events = await db.list_events()
    my_events = [dict(e) for e in events if e["photographer_id"] == photographer_id]

    return {
        "photographer": dict(user),
        "dashboard": dashboard,
        "events": my_events,
    }


# ── ENDPOINT: SAQUE ──────────────────────────────────────────────────────── #


@app.post("/photographer/withdraw")
async def request_withdrawal(body: WithdrawalRequest):
    user = await db.get_user(body.photographer_id)
    if not user or user["role"] != "photographer":
        raise HTTPException(404, "Fotógrafo não encontrado.")

    balance = await db.get_balance(body.photographer_id)
    if body.amount > balance:
        raise HTTPException(400, f"Saldo insuficiente. Disponível: R$ {balance:.2f}")

    # Debitar saldo
    await db.update_balance(body.photographer_id, -body.amount)

    withdrawal_id = await db.create_withdrawal(
        photographer_id=body.photographer_id,
        amount=body.amount,
        pix_key=body.pix_key,
        requested_at=int(time.time()),
    )

    return {
        "withdrawal_id": withdrawal_id,
        "amount": body.amount,
        "pix_key": body.pix_key,
        "status": "PENDING",
        "message": "Saque solicitado. Processamento em até 1 dia útil.",
    }


# ── ENDPOINT: AVALIAÇÕES ─────────────────────────────────────────────────── #


@app.post("/reviews", status_code=201)
async def create_review(body: ReviewCreate):
    ev = await db.get_event(body.event_id)
    if not ev:
        raise HTTPException(404, "Evento não encontrado.")
    review_id = await db.create_review(
        event_id=body.event_id,
        client_name=body.client_name,
        rating=body.rating,
        comment=body.comment,
        created_at=int(time.time()),
    )
    return {"review_id": review_id}


# ── WEBSOCKET: MONITOR PIX ───────────────────────────────────────────────── #


@app.websocket("/ws/pix/{txid}")
async def websocket_pix(websocket: WebSocket, txid: str):
    await manager.connect(txid, websocket)
    try:
        while True:
            # Manter conexão viva com ping/pong
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        manager.disconnect(txid, websocket)
        logger.info("WS desconectado: txid=%s", txid)


# ── ROTA RAIZ ─────────────────────────────────────────────────────────────── #


@app.get("/", response_class=HTMLResponse)
async def root():
    index = Path("index.html")
    if index.exists():
        return HTMLResponse(content=index.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>VORTEX PHOTOS V5+</h1><p>Coloque o index.html na raiz.</p>")


# ── ENDPOINT: DEMO IDS ───────────────────────────────────────────────────── #


@app.get("/demo/ids")
async def demo_ids():
    return DEMO_IDS


# ── ENTRYPOINT ───────────────────────────────────────────────────────────── #

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        log_level="info",
    )
