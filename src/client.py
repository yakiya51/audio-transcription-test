from __future__ import annotations

import argparse
import asyncio
import json
import wave
from pathlib import Path

import numpy as np
import websockets

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # int16


def wav_to_pcm16_mono_16khz(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        raw_frames = wav.readframes(wav.getnframes())

    # Support common PCM widths (8-bit unsigned, 16-bit signed).
    if sample_width == 1:
        audio = np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32)
        audio = (audio - 128.0) / 128.0
    elif sample_width == 2:
        audio = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if sample_rate != TARGET_SAMPLE_RATE:
        src_len = audio.shape[0]
        dst_len = int(src_len * TARGET_SAMPLE_RATE / sample_rate)
        src_x = np.linspace(0.0, 1.0, num=src_len, endpoint=False)
        dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
        audio = np.interp(dst_x, src_x, audio)

    pcm16 = np.clip(audio, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype(np.int16)
    return pcm16.tobytes()


async def receive_transcripts(websocket: websockets.ClientConnection) -> None:
    try:
        async for raw_message in websocket:
            try:
                payload = json.loads(raw_message)
            except json.JSONDecodeError:
                print(f"[server] {raw_message}")
                continue

            msg_type = payload.get("type")
            if msg_type == "transcript":
                text = payload.get("text", "")
                is_final = payload.get("final", False)
                tag = "final" if is_final else "partial"
                print(f"[{tag}] {text}")
            elif msg_type == "ready":
                print(f"[server] {payload.get('message', 'ready')}")
            elif msg_type == "done":
                print("[server] transcription complete")
                break
            else:
                print(f"[server] {payload}")
    except websockets.ConnectionClosed:
        pass


async def send_audio_stream(
    websocket: websockets.ClientConnection,
    pcm_bytes: bytes,
    chunk_duration_ms: int,
) -> None:
    bytes_per_second = TARGET_SAMPLE_RATE * TARGET_SAMPLE_WIDTH * TARGET_CHANNELS
    chunk_size = int(bytes_per_second * (chunk_duration_ms / 1000))

    for start in range(0, len(pcm_bytes), chunk_size):
        await websocket.send(pcm_bytes[start : start + chunk_size])
        await asyncio.sleep(chunk_duration_ms / 1000)

    await websocket.send("EOF")


async def run_client(server_url: str, audio_path: Path, chunk_ms: int) -> None:
    pcm_bytes = wav_to_pcm16_mono_16khz(audio_path)

    async with websockets.connect(server_url, max_size=None) as websocket:
        receiver_task = asyncio.create_task(receive_transcripts(websocket))
        await send_audio_stream(websocket, pcm_bytes, chunk_ms)
        await receiver_task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WebSocket audio streaming client")
    parser.add_argument(
        "--server-url",
        default="ws://127.0.0.1:8000/ws/transcribe",
        help="WebSocket URL of the transcription server",
    )
    parser.add_argument(
        "--audio-path",
        default="data/audio.wav",
        help="Path to a WAV file used as simulated stream input",
    )
    parser.add_argument(
        "--chunk-ms",
        type=int,
        default=250,
        help="Chunk duration in milliseconds for simulated real-time streaming",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(run_client(args.server_url, Path(args.audio_path), args.chunk_ms))
