"""Oran sınırlama (ADR 0008).

İki katman:

- `RateLimiter` (sabit pencere, süreçler arası): IP başına yeni bağlantı. Ağ geçidinin birden
  fazla kopyası olabileceği için sayaç Redis'te tutulur; Redis yoksa bellekte.
- `TokenBucket` (bağlantı başına, bellekte): ses baytı ve yazılı mesaj hızı. Bağlantı tek bir
  sürece bağlı olduğundan paylaşılması gerekmez.

Numara başına başarısız kimlik denemesi sınırı CRM'dedir (`mock_crm.app`): kimlik doğrulayan
servis, hangi istemciden gelirse gelsin, aynı numaraya yapılan denemeleri sayar.
"""

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


class RateLimiter(Protocol):
    async def hit(self, key: str, limit: int, window_s: int) -> bool:
        """Sayacı artırır; pencere içinde `limit` aşılmadıysa True."""
        ...


class MemoryRateLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._windows: dict[str, tuple[float, int]] = {}

    async def hit(self, key: str, limit: int, window_s: int) -> bool:
        now = self._clock()
        start, count = self._windows.get(key, (now, 0))
        if now - start >= window_s:
            start, count = now, 0
        count += 1
        self._windows[key] = (start, count)
        if len(self._windows) > 10_000:  # süresi dolanları at (bellek sınırsız büyümesin)
            self._windows = {k: v for k, v in self._windows.items() if now - v[0] < window_s}
        return count <= limit


class RedisRateLimiter:
    def __init__(self, url: str) -> None:
        from redis.asyncio import Redis

        self._redis: Any = Redis.from_url(url)

    async def hit(self, key: str, limit: int, window_s: int) -> bool:
        name = f"ratelimit:{key}"
        try:
            count = int(await self._redis.incr(name))
            if count == 1:
                await self._redis.expire(name, window_s)
        except Exception:
            return True  # Redis erişilemezse hizmet durmasın; /ready zaten hata gösterir
        return count <= limit


class TokenBucket:
    """`rate` birim/sn dolar, en fazla `burst` birim birikir."""

    def __init__(self, rate: float, burst: float, clock: Callable[[], float] = time.monotonic):
        self.rate = rate
        self.burst = burst
        self._clock = clock
        self._tokens = burst
        self._last = clock()

    def take(self, amount: float = 1.0) -> bool:
        now = self._clock()
        self._tokens = min(self.burst, self._tokens + (now - self._last) * self.rate)
        self._last = now
        if amount > self._tokens:
            return False
        self._tokens -= amount
        return True


BYTES_PER_SECOND = 16_000 * 2  # 16 kHz, 16 bit tek kanal: gerçek zamanlı ses


@dataclass(frozen=True)
class Limits:
    connections_per_ip: int = 30  # dakikada yeni bağlantı
    audio_realtime_factor: float = 2.0  # ses gerçek zamanın en fazla bu katı hızla gelebilir
    audio_burst_s: float = 5.0  # bağlantı kopup gelince biriken ses
    text_per_minute: int = 20
    text_burst: int = 5
    max_frame_bytes: int = 64_000  # tek ikili çerçeve (2 sn ses)

    @classmethod
    def from_env(cls) -> "Limits":
        return cls(
            connections_per_ip=int(os.environ.get("RATE_LIMIT_CONNECTIONS_PER_MIN", "30")),
            text_per_minute=int(os.environ.get("RATE_LIMIT_TEXT_PER_MIN", "20")),
        )

    def audio_bucket(self, clock: Callable[[], float] = time.monotonic) -> TokenBucket:
        rate = BYTES_PER_SECOND * self.audio_realtime_factor
        return TokenBucket(rate, rate * self.audio_burst_s, clock)

    def text_bucket(self, clock: Callable[[], float] = time.monotonic) -> TokenBucket:
        return TokenBucket(self.text_per_minute / 60, self.text_burst, clock)


def limiter_from_env() -> RateLimiter:
    url = os.environ.get("REDIS_URL")
    return RedisRateLimiter(url) if url else MemoryRateLimiter()
