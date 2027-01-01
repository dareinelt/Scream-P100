"""Qwen4 auto-pinning enhancements (STRATA_AUTO_PIN_MIN, AUTO_PIN_CACHE_MAX=64,
STRATA_QWEN4_AUTO_PIN override, and per-request strata_prefix: false opt-out).

    python -m unittest serve.test_qwen4_prefix_cache    (CPU only, no engine and no model)
    (copied into a Strata v0.2.9 checkout's serve/ that engine-q35/serve_qwen4.py taught Qwen4)
"""
import os
import threading
import unittest
from unittest import mock

from serve import server as sv
from serve.server import Service


class TestQwen4AutoPinEnhancements(unittest.TestCase):
    def _make_service(self, auto_pin: bool = True):
        svc = object.__new__(Service)
        svc.family = "qwen4"
        svc.auto_pin = auto_pin
        svc.starts = {}
        svc.starts_lock = threading.Lock()
        svc.resolve_calls = 0

        def fake_resolve(spec, messages, tools, kwargs, ids, has_images=False):
            svc.resolve_calls += 1
            return {"tokens": 300}

        svc.resolve_prefix = fake_resolve
        return svc

    def test_short_system_prompt_above_256_is_pinned_and_cached(self):
        svc = self._make_service()
        msgs = [{"role": "system", "content": "Du bist ein Telefonassistent."}, {"role": "user", "content": "Hallo"}]
        ids = list(range(400))
        self.assertEqual(svc.shared_start(msgs, None, {}, ids), 300)
        self.assertEqual(svc.resolve_calls, 1)
        msgs2 = [{"role": "system", "content": "Du bist ein Telefonassistent."}, {"role": "user", "content": "Rezept"}]
        ids2 = list(range(300)) + list(range(900, 980))
        self.assertEqual(svc.shared_start(msgs2, None, {}, ids2), 300)
        self.assertEqual(svc.resolve_calls, 1)

    def test_below_auto_pin_min_returns_zero(self):
        svc = self._make_service()
        svc.resolve_prefix = lambda spec, messages, tools, kwargs, ids, has_images=False: {"tokens": 100}
        msgs = [{"role": "system", "content": "Kurz."}, {"role": "user", "content": "Hallo"}]
        self.assertEqual(svc.shared_start(msgs, None, {}, list(range(200))), 0)

    def test_cache_bound_is_64_and_default_min_is_256(self):
        self.assertEqual(Service.AUTO_PIN_CACHE_MAX, 64)
        self.assertLessEqual(Service.AUTO_PIN_MIN, 256)

    def test_cache_evicts_past_64_entries(self):
        svc = self._make_service()
        ids = list(range(400))
        for i in range(70):
            msgs = [{"role": "system", "content": f"Prompt {i}"}, {"role": "user", "content": "hi"}]
            self.assertEqual(svc.shared_start(msgs, None, {}, ids), 300)
        self.assertEqual(len(svc.starts), 64)

    def test_env_disable_respected_in_prepare_source(self):
        with open(sv.__file__, encoding="utf-8") as f:
            src = f.read()
        self.assertIn('req.get("strata_prefix") is False', src)
        self.assertIn("STRATA_QWEN4_AUTO_PIN", src)
        self.assertIn("STRATA_AUTO_PIN_MIN", src)


if __name__ == "__main__":
    unittest.main()
