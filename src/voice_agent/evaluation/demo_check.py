"""Çalışan yığında demonun uçtan uca çalıştığını doğrular (Aşama 8 kabulü).

Tarayıcı istemcisinin yaptığını yapar: WebSocket'e bağlanır, karşılamayı (metin ve ses) alır,
yazarak kimliğini doğrular ve faturasını sorar. Sonra gözlemlenebilirlik yığınını denetler:
Prometheus araç çağrısı metriğini toplamış mı, Jaeger'da tur izi var mı, Grafana panosu yüklü mü.

    docker compose exec gateway uv run --no-sync python -m voice_agent.evaluation.demo_check

Varsayılan adresler compose ağının içindendir.
"""

import argparse
import asyncio
import json
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

IDENTITY = "Telefon numaram 0532 123 45 67, doğum tarihim 14.05.1990"
BILL = "Faturamı öğrenmek istiyorum"


async def _collect(ws: Any, until: str) -> tuple[str, int]:
    """`until` türünde mesaj gelene kadar okur: son `reply` metni ve ses çerçevesi sayısı."""
    reply = ""
    frames = 0
    while True:
        message = await asyncio.wait_for(ws.recv(), timeout=120)
        if isinstance(message, bytes):
            frames += 1
            continue
        payload = json.loads(message)
        if payload["type"] == "error":
            raise RuntimeError(f"ağ geçidi hatası: {payload['message']}")
        if payload["type"] == "reply":
            reply = payload["text"]
        if payload["type"] == until:
            if until == "audio":
                await ws.recv()  # sesin kendisi
                frames += 1
            return reply, frames


async def conversation(url: str) -> list[str]:
    import websockets

    ws_url = url.replace("http", "ws", 1).rstrip("/") + "/ws/voice"
    async with websockets.connect(ws_url, max_size=None) as ws:
        session = json.loads(await ws.recv())
        assert session["type"] == "session", session
        greeting, _ = await _collect(ws, "audio")
        assert "Merhaba" in greeting, greeting
        await ws.send(json.dumps({"type": "text", "text": IDENTITY}))
        identity, frames = await _collect(ws, "turn_end")
        assert "doğrulandı" in identity and frames > 0, (identity, frames)
        await ws.send(json.dumps({"type": "text", "text": BILL}))
        bill, frames = await _collect(ws, "turn_end")
        assert "faturanız" in bill and frames > 0, (bill, frames)
        return [greeting, identity, bill]


def _get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read())


def _eventually(check: Callable[[], bool], timeout_s: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if check():
                return True
        except OSError:
            pass
        time.sleep(2)
    return False


def check_prometheus(base: str) -> bool:
    query = urllib.parse.quote('sum(voice_tool_calls_total{outcome="ok"})')
    data = _get_json(f"{base}/api/v1/query?query={query}")
    result = data["data"]["result"]
    return bool(result) and float(result[0]["value"][1]) >= 2


def check_jaeger(base: str) -> bool:
    data = _get_json(f"{base}/api/traces?service=voice-agent-gateway&operation=voice.turn&limit=5")
    traces = data.get("data") or []
    names = {s["operationName"] for t in traces for s in t["spans"]}
    return {"voice.turn", "dialogue", "tts"} <= names


def check_grafana(base: str) -> bool:
    data = _get_json(f"{base}/api/dashboards/uid/voice-latency")
    return len(data["dashboard"]["panels"]) > 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--prometheus", default="http://prometheus:9090")
    parser.add_argument("--jaeger", default="http://jaeger:16686")
    parser.add_argument("--grafana", default="http://grafana:3000")
    args = parser.parse_args()

    started = time.perf_counter()
    replies = asyncio.run(conversation(args.url))
    conversation_s = time.perf_counter() - started
    results = {
        "Prometheus araç metriği": _eventually(lambda: check_prometheus(args.prometheus)),
        "Jaeger tur izi": _eventually(lambda: check_jaeger(args.jaeger)),
        "Grafana panosu": _eventually(lambda: check_grafana(args.grafana)),
    }
    print(f"Görüşme ({conversation_s:.1f} sn):")
    for reply in replies:
        print(f"  Asistan: {reply}")
    for name, ok in results.items():
        print(f"{'✓' if ok else '✗'} {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
