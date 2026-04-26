# whisper-transcriber

Transcribe vídeos y audios con [OpenAI Whisper](https://github.com/openai/whisper) usando aceleración CUDA. Soporta archivos locales y descarga automática desde YouTube y otras plataformas vía [yt-dlp](https://github.com/yt-dlp/yt-dlp).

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

`uv sync` descarga PyTorch cu118 y todas las dependencias automáticamente.

## Uso

### Archivo local

```bash
# Transcripción básica (salida por stdout)
uv run python main.py video.mp4

# Guardar en archivo con modelo y idioma específicos
uv run python main.py video.mp4 -m medium -l es -o transcripcion.txt

# Traducir al inglés
uv run python main.py video.mp4 -t translate
```

### Lista de URLs (descarga + transcripción en lote)

Crea un fichero `lista.txt` con una URL por línea (las líneas que empiezan por `#` se ignoran):

```
# Documentales
https://www.youtube.com/watch?v=XXXXXXXXXXX
https://www.youtube.com/watch?v=YYYYYYYYYYY

# Conferencias
https://vimeo.com/ZZZZZZZZZ
```

```bash
# Descargar, renombrar y transcribir todos los vídeos
uv run python main.py -f lista.txt

# Especificar directorio de salida y modelo
uv run python main.py -f lista.txt -d mis_videos -m medium -l es
```

Para cada URL el proceso es:
1. Descarga el vídeo con yt-dlp en la mejor calidad disponible.
2. Renombra el archivo al título del vídeo (sanitizado para el sistema de ficheros).
3. Genera una transcripción `.txt` con el mismo nombre en el mismo directorio.

### Opciones

| Opción | Corta | Por defecto | Descripción |
|--------|-------|-------------|-------------|
| `--fichero-lista` | `-f` | — | Fichero con URLs a descargar y transcribir |
| `--modelo` | `-m` | `small` | Modelo Whisper: `tiny`, `base`, `small`, `medium`, `large`, `large-v2`, `large-v3` |
| `--idioma` | `-l` | autodetección | Código ISO del idioma: `es`, `en`, `fr`… |
| `--salida` | `-o` | stdout | Archivo `.txt` de salida (solo en modo archivo local) |
| `--directorio` | `-d` | `descargas/` | Directorio de salida en modo lista |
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

Las URLs admiten cualquier plataforma compatible con yt-dlp: YouTube, Vimeo, Twitch, Twitter/X, etc.

## Dependencias principales

- [`openai-whisper`](https://github.com/openai/whisper) — modelo de transcripción
- [`yt-dlp`](https://github.com/yt-dlp/yt-dlp) — descarga de vídeos
- [`torch` (cu118)](https://pytorch.org/) — backend CUDA (soporta Pascal CC 6.1 en adelante)
- [`ffmpeg`](https://ffmpeg.org/) — decodificación de vídeo/audio (instalado a nivel de sistema)
