"""A small in-process cache with a time-to-live, shared by the endpoints that need it.

Key = endpoint name + every request parameter that changes the result (sorted JSON).
The data never changes while the server runs, so entries simply expire after TTL_SECONDS;
rebuilding the data requires a server restart, which also empties the cache.
"""

import json
import time

TTL_SECONDS = 600


class TTLCache:
    def __init__(self, ttl=TTL_SECONDS):
        self.ttl = ttl
        self._store = {}

    def get(self, key):
        item = self._store.get(key)
        if item is None:
            return None
        saved_at, value = item
        if time.monotonic() - saved_at > self.ttl:
            del self._store[key]
            return None
        return value

    def set(self, key, value):
        self._store[key] = (time.monotonic(), value)

    def clear(self):
        self._store.clear()


cache = TTLCache()


def make_key(name, params):
    return f"{name}:{json.dumps(params, sort_keys=True, default=str)}"
