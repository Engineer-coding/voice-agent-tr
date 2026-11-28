"""Tur iptali. Müşteri araya girdiğinde ses oturumu belirteci iptal eder; diyalog yöneticisi ve
LLM her adımda kontrol eder. Belirteç iş parçacıkları arasında paylaşılır (`threading.Event`)."""

import threading


class TurnCancelled(Exception):
    """Tur, müşteri araya girdiği için yarıda kesildi."""


class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise TurnCancelled
