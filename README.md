# whisper-transcriber

Transcribe vídeos y audios locales con [OpenAI Whisper](https://github.com/openai/whisper) usando aceleración CUDA.

## Requisitos

| Herramienta | Versión mínima |
|-------------|---------------|
| Python      | 3.13          |
| uv          | 0.9+          |
| ffmpeg      | cualquiera    |
| CUDA        | 11.8+ (driver compatible con 12.x/13.x) |

> Si no hay GPU disponible la transcripción se ejecuta en CPU automáticamente (más lenta).

## Instalación

```bash
git clone <repositorio>
cd whisper-transcriber
uv sync
```

`uv sync` descarga PyTorch con soporte CUDA 12.8 y todas las dependencias de forma automática.

## Uso

```bash
# Transcripción básica (salida por stdout)
uv run python main.py video.mp4

# Especificar modelo y guardar en archivo
uv run python main.py video.mp4 -m medium -o transcripcion.txt

# Forzar idioma español
uv run python main.py video.mp4 -l es

# Traducir al inglés (independientemente del idioma del vídeo)
uv run python main.py video.mp4 -t translate
```

### Opciones

| Opción | Corta | Por defecto | Descripción |
|--------|-------|-------------|-------------|
| `--modelo` | `-m` | `small` | Modelo Whisper: `tiny`, `base`, `small`, `medium`, `large`, `large-v2`, `large-v3` |
| `--idioma` | `-l` | autodetección | Código ISO del idioma del audio (`es`, `en`, `fr`, ...) |
| `--salida` | `-o` | stdout | Archivo `.txt` donde guardar la transcripción |
| `--tarea` | `-t` | `transcribe` | `transcribe` conserva el idioma; `translate` traduce al inglés |

## Modelos disponibles

| Modelo | VRAM aprox. | Velocidad relativa |
|--------|-------------|-------------------|
| tiny   | ~1 GB       | muy rápido        |
| base   | ~1 GB       | rápido            |
| small  | ~2 GB       | equilibrado ✓     |
| medium | ~5 GB       | preciso           |
| large-v3 | ~10 GB  | máxima precisión  |

> Con una GTX 1050 Ti (4 GB VRAM) se recomiendan los modelos `small` o `base`.

## Formatos de entrada compatibles

Cualquier formato soportado por ffmpeg: `.mp4`, `.mkv`, `.avi`, `.mov`, `.mp3`, `.wav`, `.ogg`, `.flac`, etc.

## Dependencias principales

- [`openai-whisper`](https://github.com/openai/whisper) — modelo de transcripción
- [`torch` (cu118)](https://pytorch.org/) — backend CUDA (soporta Pascal CC 6.1 en adelante)
- [`ffmpeg`](https://ffmpeg.org/) — decodificación de vídeo/audio (instalado a nivel de sistema)
