"""Small async Redis-compatible store with lazy, real-time TTL eviction."""
import time


class MemoryStore:
    def __init__(self):
        self._values = {}
        self._expires_at = {}

    def _evict_if_expired(self, key):
        expiry = self._expires_at.get(key)
        if expiry is not None and expiry <= time.time():
            self._values.pop(key, None)
            self._expires_at.pop(key, None)

    async def get(self, key):
        self._evict_if_expired(key)
        return self._values.get(key)

    async def setex(self, key, seconds, value):
        self._values[key] = str(value)
        self._expires_at[key] = time.time() + float(seconds)
        return True

    async def incr(self, key):
        self._evict_if_expired(key)
        value = int(self._values.get(key, "0")) + 1
        self._values[key] = str(value)
        return value

    async def expire(self, key, seconds):
        self._evict_if_expired(key)
        if key not in self._values:
            return False
        self._expires_at[key] = time.time() + float(seconds)
        return True

    async def delete(self, key):
        existed = key in self._values
        self._values.pop(key, None)
        self._expires_at.pop(key, None)
        return int(existed)
