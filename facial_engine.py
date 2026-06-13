"""
VORTEX PHOTOS V5+ — facial_engine.py
Motor de Visão Computacional com OpenCV DNN (YuNet + SFace) e EasyOCR.
"""

import cv2
import numpy as np
import easyocr
import logging
import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger("vortex.engine")

# ── Pesos das redes neurais ────────────────────────────────────────────────── #
MODEL_DIR = Path("models")
YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)

MAX_WIDTH = 1200
FACE_CROP_SIZE = 112
EMBEDDING_DIM = 128


def _download_model(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Baixando modelo: %s → %s", url, dest)
    urllib.request.urlretrieve(url, dest)
    logger.info("Modelo salvo: %s", dest)


class ImageProcessingEngine:
    """
    Motor principal de processamento de imagens esportivas.
    Inicialize uma única instância e reutilize em todo o ciclo de vida.
    """

    def __init__(self) -> None:
        # ── Verificar e baixar modelos ──────────────────────────────── #
        if not YUNET_PATH.exists():
            _download_model(YUNET_URL, YUNET_PATH)
        if not SFACE_PATH.exists():
            _download_model(SFACE_URL, SFACE_PATH)

        # ── Instanciar detectores ───────────────────────────────────── #
        self._detector = cv2.FaceDetectorYN.create(
            str(YUNET_PATH),
            "",
            (320, 320),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5000,
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(SFACE_PATH), "")

        # ── EasyOCR (CPU, sem GPU por padrão) ──────────────────────── #
        self._ocr_reader = easyocr.Reader(["en", "pt"], gpu=False, verbose=False)

        logger.info("ImageProcessingEngine inicializado com sucesso.")

    # ------------------------------------------------------------------ #
    #  MARCA D'ÁGUA DIAGONAL DINÂMICA                                      #
    # ------------------------------------------------------------------ #

    def apply_diagonal_watermark(
        self,
        image_path: str,
        output_path: str,
        watermark_text: str = "VORTEX PHOTOS",
    ) -> str:
        """
        Redimensiona para no máximo 1200px largura, calcula brilho médio
        e aplica marca d'água inclinada (35°) clara ou escura conforme brilho.
        Retorna o caminho do arquivo gerado.
        """
        img = Image.open(image_path).convert("RGB")

        # ── Redimensionar mantendo proporção ──────────────────────── #
        w, h = img.size
        if w > MAX_WIDTH:
            ratio = MAX_WIDTH / w
            img = img.resize((MAX_WIDTH, int(h * ratio)), Image.LANCZOS)
            w, h = img.size

        # ── Calcular brilho médio em escala de cinza ──────────────── #
        gray = img.convert("L")
        brightness = np.array(gray).mean()

        # Texto claro (branco com sombra escura) sobre fundos escuros
        # Texto escuro (preto com sombra branca) sobre fundos claros
        if brightness < 128:
            text_color = (255, 255, 255, 210)
            shadow_color = (0, 0, 0, 140)
        else:
            text_color = (20, 20, 20, 200)
            shadow_color = (255, 255, 255, 130)

        # ── Criar camada de marca d'água ────────────────────────────── #
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        font_size = max(28, w // 18)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except Exception:
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", font_size)
            except Exception:
                font = ImageFont.load_default()

        # ── Calcular dimensões do texto ───────────────────────────── #
        bbox = draw.textbbox((0, 0), watermark_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        # ── Preencher a imagem com repetições diagonais ─────────────── #
        step_x = int(text_w * 1.6)
        step_y = int(text_h * 3.5)
        angle = -35

        import math
        diagonal = int(math.sqrt(w ** 2 + h ** 2))

        for row in range(-diagonal, diagonal + step_y, step_y):
            for col in range(-diagonal, diagonal + step_x, step_x):
                # Criar sub-camada rotacionada por texto
                txt_img = Image.new("RGBA", (text_w + 20, text_h + 20), (0, 0, 0, 0))
                td = ImageDraw.Draw(txt_img)
                # Sombra
                td.text((2, 2), watermark_text, font=font, fill=shadow_color)
                # Texto principal
                td.text((0, 0), watermark_text, font=font, fill=text_color)
                txt_rot = txt_img.rotate(angle, expand=True, resample=Image.BICUBIC)
                overlay.paste(txt_rot, (col, row), txt_rot)

        # ── Compor sobre original ─────────────────────────────────── #
        base = img.convert("RGBA")
        combined = Image.alpha_composite(base, overlay)
        result = combined.convert("RGB")
        result.save(output_path, "JPEG", quality=85, optimize=True)
        logger.debug("Marca d'água aplicada: %s → %s", image_path, output_path)
        return output_path

    # ------------------------------------------------------------------ #
    #  DETECÇÃO, ALINHAMENTO E EMBEDDING FACIAL                           #
    # ------------------------------------------------------------------ #

    def extract_face_and_embedding(
        self, image_path: str, face_output_path: str
    ) -> tuple[str | None, bytes | None]:
        """
        Detecta o rosto principal, alinha, corta em 112x112 e extrai
        embedding de 128 floats em bytes brutos float32.
        Retorna (caminho_do_crop, bytes_embedding) ou (None, None).
        """
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            logger.warning("Não foi possível carregar imagem: %s", image_path)
            return None, None

        h, w = img_bgr.shape[:2]

        # ── Ajustar inputSize dinamicamente ao tamanho real ──────── #
        self._detector.setInputSize((w, h))

        ret_code, faces = self._detector.detect(img_bgr)

        if ret_code != 0 or faces is None or len(faces) == 0:
            logger.debug("Nenhum rosto detectado em: %s", image_path)
            return None, None

        # Pegar face com maior score de confiança
        best_face = sorted(faces, key=lambda f: f[-1], reverse=True)[0]
        face_row = best_face.reshape(1, -1)

        # ── Alinhar e cortar face (112x112) ──────────────────────── #
        aligned = self._recognizer.alignCrop(img_bgr, face_row)
        cv2.imwrite(face_output_path, aligned)

        # ── Extrair embedding de 128 dimensões ────────────────────── #
        feature = self._recognizer.feature(aligned)
        embedding_bytes = feature.astype(np.float32).tobytes()

        logger.debug("Embedding extraído: %d bytes → %s", len(embedding_bytes), image_path)
        return face_output_path, embedding_bytes

    # ------------------------------------------------------------------ #
    #  COMPARAÇÃO DE EMBEDDINGS (COSINE SIMILARITY)                       #
    # ------------------------------------------------------------------ #

    def compare_embeddings(self, embedding_a: bytes, embedding_b: bytes) -> float:
        """
        Compara dois embeddings float32 usando SFace (FR_COSINE).
        Retorna similaridade em porcentagem real de 0.0 a 100.0.
        """
        if not embedding_a or not embedding_b:
            return 0.0

        try:
            arr_a = np.frombuffer(embedding_a, dtype=np.float32).reshape(1, EMBEDDING_DIM)
            arr_b = np.frombuffer(embedding_b, dtype=np.float32).reshape(1, EMBEDDING_DIM)

            # FaceRecognizerSF.match retorna similaridade de cosseno (0.0 a 1.0)
            score = self._recognizer.match(arr_a, arr_b, cv2.FaceRecognizerSF.FR_COSINE)

            # Converter para escala percentual (score entre -1 e 1 → 0 a 100%)
            percentage = float(np.clip((score + 1.0) / 2.0 * 100.0, 0.0, 100.0))
            return round(percentage, 2)
        except Exception as exc:
            logger.error("Erro ao comparar embeddings: %s", exc)
            return 0.0

    # ------------------------------------------------------------------ #
    #  OCR NEURAL PARA NÚMERO DE PEITO (BIB NUMBER)                       #
    # ------------------------------------------------------------------ #

    def extract_bib_number_ocr(self, image_path: str) -> str | None:
        """
        Usa EasyOCR para detectar números de peito (2-5 dígitos) com
        confiança mínima de 40%. Nunca trava — exceções são capturadas.
        """
        try:
            img_bgr = cv2.imread(image_path)
            if img_bgr is None:
                return None

            h, w = img_bgr.shape[:2]

            # Foco na região inferior-central da imagem onde costuma estar o peito
            roi_y_start = h // 3
            roi = img_bgr[roi_y_start:, :]

            results = self._ocr_reader.readtext(roi, detail=1)

            candidates: list[tuple[float, str]] = []
            for (_, text, confidence) in results:
                text_clean = text.strip().replace(" ", "")
                if (
                    confidence >= 0.40
                    and text_clean.isdigit()
                    and 2 <= len(text_clean) <= 5
                ):
                    candidates.append((confidence, text_clean))

            if not candidates:
                # Tentar imagem completa se não encontrou na ROI
                results_full = self._ocr_reader.readtext(img_bgr, detail=1)
                for (_, text, confidence) in results_full:
                    text_clean = text.strip().replace(" ", "")
                    if (
                        confidence >= 0.40
                        and text_clean.isdigit()
                        and 2 <= len(text_clean) <= 5
                    ):
                        candidates.append((confidence, text_clean))

            if candidates:
                # Retornar o candidato com maior confiança
                candidates.sort(key=lambda x: x[0], reverse=True)
                bib = candidates[0][1]
                logger.debug("BIB number detectado: %s (conf=%.2f)", bib, candidates[0][0])
                return bib

            return None

        except Exception as exc:
            logger.error("Erro no OCR de bib number em %s: %s", image_path, exc)
            return None

    # ------------------------------------------------------------------ #
    #  UTILITÁRIO: PROCESSAR SELFIE EM MEMÓRIA                            #
    # ------------------------------------------------------------------ #

    def extract_embedding_from_bytes(self, image_bytes: bytes) -> bytes | None:
        """
        Extrai embedding de uma imagem fornecida como bytes (ex: selfie upload).
        Retorna os bytes float32 do embedding ou None se não detectar rosto.
        """
        try:
            nparr = np.frombuffer(image_bytes, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                return None

            h, w = img_bgr.shape[:2]
            self._detector.setInputSize((w, h))
            ret_code, faces = self._detector.detect(img_bgr)

            if ret_code != 0 or faces is None or len(faces) == 0:
                return None

            best_face = sorted(faces, key=lambda f: f[-1], reverse=True)[0]
            face_row = best_face.reshape(1, -1)
            aligned = self._recognizer.alignCrop(img_bgr, face_row)
            feature = self._recognizer.feature(aligned)
            return feature.astype(np.float32).tobytes()
        except Exception as exc:
            logger.error("Erro ao extrair embedding de bytes: %s", exc)
            return None
