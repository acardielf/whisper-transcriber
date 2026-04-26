import argparse
import sys
from pathlib import Path

import torch
import whisper


MODELOS_DISPONIBLES = ["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"]


def transcribir(ruta_archivo: str, modelo: str, idioma: str | None, salida: str | None, tarea: str) -> None:
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

    if dispositivo == "cpu":
        print("Advertencia: CUDA no disponible, usando CPU (más lento).", file=sys.stderr)
    else:
        nombre_gpu = torch.cuda.get_device_name(0)
        print(f"Usando GPU: {nombre_gpu}", file=sys.stderr)

    print(f"Cargando modelo '{modelo}'...", file=sys.stderr)
    modelo_whisper = whisper.load_model(modelo, device=dispositivo)

    opciones = {"task": tarea}
    if idioma:
        opciones["language"] = idioma

    print(f"Transcribiendo '{ruta_archivo}'...", file=sys.stderr)
    resultado = modelo_whisper.transcribe(ruta_archivo, **opciones)

    texto = resultado["text"].strip()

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
    parser.add_argument("archivo", help="Ruta al archivo de vídeo o audio")
    parser.add_argument(
        "-m", "--modelo",
        default="small",
        choices=MODELOS_DISPONIBLES,
        help="Modelo Whisper a usar (por defecto: small)",
    )
    parser.add_argument(
        "-l", "--idioma",
        default=None,
        help="Código de idioma, p. ej. 'es', 'en', 'fr' (autodetección si se omite)",
    )
    parser.add_argument(
        "-o", "--salida",
        default=None,
        help="Archivo de texto donde guardar la transcripción (por defecto: stdout)",
    )
    parser.add_argument(
        "-t", "--tarea",
        default="transcribe",
        choices=["transcribe", "translate"],
        help="'transcribe' mantiene el idioma original; 'translate' traduce al inglés (por defecto: transcribe)",
    )

    args = parser.parse_args()

    if not Path(args.archivo).exists():
        print(f"Error: el archivo '{args.archivo}' no existe.", file=sys.stderr)
        sys.exit(1)

    transcribir(args.archivo, args.modelo, args.idioma, args.salida, args.tarea)


if __name__ == "__main__":
    main()
