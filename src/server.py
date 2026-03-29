from __future__ import annotations
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from transcribe import StreamingTranscriber, StreamingTranscriberConfig


app = FastAPI(title="Streaming Audio Transcription Server")


@app.get("/")
async def root() -> dict[str, str]:
    return {"status": "ok", "ws": "/ws/transcribe"}


@app.websocket("/ws/transcribe")
async def transcribe_websocket(websocket: WebSocket) -> None:
    await websocket.accept()

    transcriber = StreamingTranscriber(
        StreamingTranscriberConfig(
            sample_rate=16000,
            chunk_seconds=2.0,
            model_name="small",
            device="auto",
            compute_type="int8",
            language="en",
        )
    )

    await websocket.send_json(
        {
            "type": "ready",
            "message": "Send raw PCM16 LE mono 16 kHz audio bytes. Send text 'EOF' to flush.",
        }
    )

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            text = message.get("text")
            if text is not None:
                if text.strip().upper() == "EOF":
                    final_parts = await asyncio.to_thread(transcriber.flush)
                    for part in final_parts:
                        await websocket.send_json(
                            {"type": "transcript", "text": part, "final": True}
                        )
                    await websocket.send_json({"type": "done"})
                    break

                await websocket.send_json(
                    {
                        "type": "info",
                        "message": "Text control messages supported: EOF",
                    }
                )
                continue

            audio_bytes = message.get("bytes")
            if audio_bytes is None:
                continue

            parts = await asyncio.to_thread(transcriber.push_audio, audio_bytes)
            for part in parts:
                await websocket.send_json(
                    {"type": "transcript", "text": part, "final": False}
                )

    except WebSocketDisconnect:
        return
