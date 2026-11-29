"""Demo denetimi (Aşama 8 kabulü): gerçek bir sunucuya WebSocket ile bağlanıp görüşme yapar."""

import asyncio
import socket
import threading
import time
from collections.abc import Iterator

import pytest
import uvicorn
from fastapi.testclient import TestClient

from tests.test_voice_gateway import Harness
from voice_agent.evaluation.demo_check import conversation


@pytest.fixture
def server_url(crm_http: TestClient) -> Iterator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(Harness(crm_http).app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


def test_demo_conversation_against_running_server(server_url: str) -> None:
    greeting, identity, bill = asyncio.run(conversation(server_url))
    assert "Merhaba" in greeting
    assert "doğrulandı" in identity
    assert "faturanız" in bill
