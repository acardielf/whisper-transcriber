import argparse
import re
import sys
from pathlib import Path

import torch
import whisper
import yt_dlp


MODELOS_DISPONIBLES = ["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"]


def sanitizar_nombre(nombre: str) -> str:
    nombre = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", nombre)
    nombre = re.sub(r"\s+", "_", nombre.strip())
    return nombre[:180] or "video"


def obtener_dispositivo() -> str:
    if torch.cuda.is_available():
        print(f"Usando GPU: {torch.cuda.get_device_name(0)}", file=sys.stderr)
        return "cuda"
    print("Advertencia: CUDA no disponible, usando CPU (más lento).", file=sys.stderr)
    return "cpu"


def cargar_modelo(nombre_modelo: str, dispositivo: str):
    print(f"Cargando modelo '{nombre_modelo}'...", file=sys.stderr)
    return whisper.load_model(nombre_modelo, device=dispositivo)


def transcribir_archivo(ruta: Path, modelo_whisper, idioma: str | None, tarea: str) -> str:
    opciones: dict = {"task": tarea}
    if idioma:
        opciones["language"] = idioma
    resultado = modelo_whisper.transcribe(str(ruta), **opciones)
    return resultado["text"].strip()


def descargar_video(url: str, directorio: Path) -> Path:
    """Descarga la URL con yt-dlp usando el ID como nombre temporal,
    luego renombra al título sanitizado y devuelve la ruta final."""
    directorio.mkdir(parents=True, exist_ok=True)

    opciones = {
        "outtmpl": str(directorio / "%(id)s.%(ext)s"),
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "quiet": False,
        "no_warnings": False,
    }

    with yt_dlp.YoutubeDL(opciones) as ydl:
        info = ydl.extract_info(url, download=True)

    video_id = info["id"]
    titulo = sanitizar_nombre(info.get("title", video_id))

    ruta_original = directorio / f"{video_id}.mp4"
    ruta_final = directorio / f"{titulo}.mp4"

    # Evitar colisión si ya existe un archivo con el mismo título
    if ruta_final.exists() and ruta_final != ruta_original:
        ruta_final = directorio / f"{titulo}_{video_id}.mp4"

    if ruta_original.exists() and ruta_original != ruta_final:
        ruta_original.rename(ruta_final)

    return ruta_final


def procesar_lista(ruta_lista: Path, directorio: Path, modelo: str, idioma: str | None, tarea: str) -> None:
    urls = [
        linea.strip()
        for linea in ruta_lista.read_text(encoding="utf-8").splitlines()
        if linea.strip() and not linea.strip().startswith("#")
    ]

    if not urls:
        print("Error: el fichero de lista está vacío.", file=sys.stderr)
        sys.exit(1)

    dispositivo = obtener_dispositivo()
    modelo_whisper = cargar_modelo(modelo, dispositivo)

    errores: list[tuple[str, str]] = []

    for i, url in enumerate(urls, 1):
        print(f"\n[{i}/{len(urls)}] {url}", file=sys.stderr)
        try:
            print("  Descargando...", file=sys.stderr)
            ruta_video = descargar_video(url, directorio)
            print(f"  Guardado en:   {ruta_video}", file=sys.stderr)

            print("  Transcribiendo...", file=sys.stderr)
            texto = transcribir_archivo(ruta_video, modelo_whisper, idioma, tarea)

            ruta_txt = ruta_video.with_suffix(".txt")
            ruta_txt.write_text(texto, encoding="utf-8")
            print(f"  Transcripción: {ruta_txt}", file=sys.stderr)

        except Exception as exc:
            print(f"  Error: {exc}", file=sys.stderr)
            errores.append((url, str(exc)))

    print(f"\nCompletado: {len(urls) - len(errores)}/{len(urls)} vídeos procesados.", file=sys.stderr)
    if errores:
        print("Errores:", file=sys.stderr)
        for url, err in errores:
            print(f"  {url}: {err}", file=sys.stderr)
        sys.exit(1)


def modo_archivo(ruta_archivo: Path, modelo: str, idioma: str | None, salida: str | None, tarea: str) -> None:
    dispositivo = obtener_dispositivo()
    modelo_whisper = cargar_modelo(modelo, dispositivo)

    print(f"Transcribiendo '{ruta_archivo}'...", file=sys.stderr)
    texto = transcribir_archivo(ruta_archivo, modelo_whisper, idioma, tarea)

    if salida:
        Path(salida).write_text(texto, encoding="utf-8")
        print(f"Transcripción guardada en '{salida}'", file=sys.stderr)
    else:
        print(texto)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="transcribe",
        description="Transcribe vídeos y audios con OpenAI Whisper acelerado por CUDA.",
    )

    parser.add_argument(
        "archivo",
        nargs="?",
        help="Ruta al archivo de vídeo o audio local",
    )
    parser.add_argument(
        "-f", "--fichero-lista",
        metavar="LISTA",
        help="Fichero con URLs a descargar y transcribir (una por línea, # para comentarios)",
    )
    parser.add_argument(
        "-m", "--modelo",
        default="small",
        choices=MODELOS_DISPONIBLES,
        help="Modelo Whisper (por defecto: small)",
    )
    parser.add_argument(
        "-l", "--idioma",
        default=None,
        help="Código de idioma: 'es', 'en', 'fr'… (autodetección si se omite)",
    )
    parser.add_argument(
        "-o", "--salida",
        default=None,
        help="Archivo .txt de salida en modo archivo local (por defecto: stdout)",
    )
    parser.add_argument(
        "-d", "--directorio",
        default="descargas",
        help="Directorio donde guardar vídeos y transcripciones en modo lista (por defecto: descargas/)",
    )
    parser.add_argument(
        "-t", "--tarea",
        default="transcribe",
        choices=["transcribe", "translate"],
        help="'transcribe' conserva el idioma; 'translate' traduce al inglés (por defecto: transcribe)",
    )

    args = parser.parse_args()

    if not args.archivo and not args.fichero_lista:
        parser.error("Debes proporcionar un archivo local o --fichero-lista con URLs.")

    if args.fichero_lista:
        ruta_lista = Path(args.fichero_lista)
        if not ruta_lista.exists():
            print(f"Error: el fichero '{args.fichero_lista}' no existe.", file=sys.stderr)
            sys.exit(1)
        procesar_lista(ruta_lista, Path(args.directorio), args.modelo, args.idioma, args.tarea)
    else:
        ruta = Path(args.archivo)
        if not ruta.exists():
            print(f"Error: el archivo '{args.archivo}' no existe.", file=sys.stderr)
            sys.exit(1)
        modo_archivo(ruta, args.modelo, args.idioma, args.salida, args.tarea)


if __name__ == "__main__":
    main()
