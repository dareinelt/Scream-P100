"""GET /v1/load (serve/loadinfo.py): what a monitor reads about the server - the requests running and waiting, the batch slots,
the state and the tokens of the last minute.  Nothing of a request's content.

    python -m unittest serve.test_load_report        (CPU only, no engine and no model)
    (copied into a Strata v0.2.9 checkout's serve/ that engine-q35/serve_qwen4.py taught Qwen4)
"""
import http.client
import json
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import loadinfo, server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["service", "status", "accepting", "active_requests", "queued_requests", "max_requests", "available_requests",
        "hard_limit", "requests_per_instance", "instances", "reasons", "throughput", "measured_at"]
LONG = "word " * 400


class Slots(MockEngine):
    """`batch` slots as StrataEngine.generate_batched has them: a request waits for a free one and tells the server when it got
    it.  Its replies stop after the first token until `go` is set."""

    def __init__(self, tok, text, batch, delay_s=0.0):
        super().__init__(tok, text, delay_s=delay_s)
        self.batch, self.free, self.go = batch, threading.Semaphore(batch), threading.Event()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        while not self.free.acquire(timeout=0.02):
            if cancel.is_set():
                return
        try:
            cancel._strata_queue_started()
            for i, t in enumerate(super().generate(ids, max_new, sampling, cancel)):
                while i and not self.go.wait(0.02):
                    if cancel.is_set():
                        return
                yield t
        finally:
            self.free.release()


class Served(unittest.TestCase):
    def start(self, engine):
        self.svc = Service(engine, engine.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def connect(self):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=20)
        self.addCleanup(c.close)
        return c

    def get(self, headers=None):
        c = self.connect()
        c.request("GET", "/v1/load", headers=headers or {})
        r = c.getresponse()
        return r.status, dict(r.getheaders()), json.loads(r.read())

    def load(self):
        code, _, body = self.get()
        self.assertEqual(code, 200, body)
        return body

    def post(self, stream=False):
        c = self.connect()
        c.request("POST", "/v1/chat/completions", json.dumps({"stream": stream, "messages": [{"role": "user", "content": "hi"}]}),
                  {"Content-Type": "application/json"})
        return c

    def wait_load(self, cond, what):
        end = time.monotonic() + 10
        while True:
            body = self.load()
            if cond(body):
                return body
            self.assertLess(time.monotonic(), end, f"waited for {what}: {body}")
            time.sleep(0.02)

    def test_idle(self):
        self.start(MockEngine(ByteTokenizer(), "ok"))
        code, headers, body = self.get()
        self.assertEqual((code, headers["Cache-Control"], list(body)), (200, "no-store", KEYS))
        self.assertEqual(body | {"measured_at": None}, {
            "service": "llm", "status": "ok", "accepting": True, "active_requests": 0, "queued_requests": 0, "max_requests": 1,
            "available_requests": 1, "hard_limit": None, "requests_per_instance": None, "instances": None, "reasons": [],
            "throughput": {"unit": "tokens", "window_s": 60, "units": 0, "busy_s": 0, "per_second": 0}, "measured_at": None})
        self.assertRegex(body["measured_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")

    def test_the_login_is_that_of_v1_models(self):
        self.start(MockEngine(ByteTokenizer(), "ok"))
        self.svc.api_key = "secret"
        for headers, want in ((None, 401), ({"Authorization": "Bearer wrong"}, 401), ({"Authorization": "Bearer secret"}, 200),
                              ({"x-api-key": "secret"}, 200)):
            self.assertEqual(self.get(headers)[0], want, headers)

    def test_running_and_waiting_requests(self):
        engine = Slots(ByteTokenizer(), "ok", batch=2)
        self.start(engine)
        asked = [self.post() for _ in range(3)]
        body = self.wait_load(lambda b: (b["active_requests"], b["queued_requests"]) == (3, 1), "two running, one waiting")
        self.assertEqual((body["status"], body["accepting"], body["max_requests"], body["available_requests"]), ("ok", True, 2, 0))
        engine.go.set()                                                  # the waiting one gets a slot
        for c in asked:
            self.assertEqual(c.getresponse().status, 200)
        body = self.wait_load(lambda b: not b["active_requests"], "all done")
        self.assertEqual((body["queued_requests"], body["available_requests"], body["throughput"]["units"]), (0, 2, 9))

    def test_one_turn_at_a_time(self):
        self.start(MockEngine(ByteTokenizer(), "ok"))
        self.svc.fifo.acquire()                                          # another request holds the turn
        asked = [self.post() for _ in range(2)]
        body = self.wait_load(lambda b: b["queued_requests"] == 2, "two waiting")
        self.assertEqual((body["active_requests"], body["max_requests"], body["available_requests"]), (2, 1, 0))
        self.svc.fifo.release()
        for c in asked:
            self.assertEqual(c.getresponse().status, 200)
        self.wait_load(lambda b: (b["active_requests"], b["queued_requests"]) == (0, 0), "all done")

    def test_the_tokens_of_a_reply_still_being_written_and_a_client_that_leaves(self):
        self.start(MockEngine(ByteTokenizer(), LONG, delay_s=0.01))
        c = self.post(stream=True)
        r = c.getresponse()
        for _ in range(40):
            r.fp.readline()
        body = self.wait_load(lambda b: b["throughput"]["units"] >= 10 and b["throughput"]["per_second"], "tokens")
        self.assertEqual((body["active_requests"], body["queued_requests"]), (1, 0))
        t = body["throughput"]
        self.assertEqual(t["per_second"], round(t["units"] / t["busy_s"], 1))
        r.close()
        c.close()
        body = self.wait_load(lambda b: not b["active_requests"], "the client that left")
        self.assertLess(body["throughput"]["units"], len(LONG))

    def test_a_waiting_client_that_leaves(self):
        beat = mock.patch.object(server, "QUEUE_BEAT_S", 0.1)   # Strata notes it at the next keep-alive (10 s)
        beat.start()
        self.addCleanup(beat.stop)
        self.start(MockEngine(ByteTokenizer(), "ok"))
        self.svc.fifo.acquire()
        self.addCleanup(self.svc.fifo.release)
        c = self.post(stream=True)
        r = c.getresponse()
        self.wait_load(lambda b: b["queued_requests"] == 1, "one waiting")
        r.close()
        c.close()
        self.wait_load(lambda b: (b["active_requests"], b["queued_requests"]) == (0, 0), "gone")


class State(unittest.TestCase):
    def setUp(self):
        self.engine = MockEngine(ByteTokenizer(), "ok")
        self.svc = Service(self.engine, self.engine.tok, None)

    def state(self):
        b = loadinfo.report(self.svc)
        self.assertEqual(bool(b["reasons"]), b["status"] != "ok" or not b["accepting"], b)
        return b["status"], b["accepting"], b["max_requests"]

    def test_the_model(self):
        self.engine.alive = lambda: False                                 # StrataEngine's fields from here on
        self.engine.unloaded = True                                       # idle: the next request loads it
        self.assertEqual(self.state(), ("ok", True, 1))
        self.svc.requested_slots = 4                                      # "lazy_load": the engine knows no slots yet
        self.assertEqual(self.state(), ("ok", True, 4))
        self.engine.starting = True
        self.assertEqual(self.state(), ("degraded", True, 4))
        self.engine.starting, self.engine.unloaded = False, False         # it died
        self.assertEqual(self.state(), ("degraded", True, 4))
        self.engine.max_context = 0                                       # and the start after that failed: tried again
        self.assertEqual(self.state(), ("degraded", True, 4))
        self.assertIn("fehlgeschlagen", loadinfo.report(self.svc)["reasons"][0])

    def test_requests_while_the_model_loads_are_waiting(self):
        self.engine.alive = lambda: False
        self.engine.starting = True
        self.svc.reserve_inference()
        b = loadinfo.report(self.svc)
        self.assertEqual((b["active_requests"], b["queued_requests"]), (1, 1))

    def test_a_full_queue_and_a_server_that_ends(self):
        self.svc.max_queue = 0
        self.assertTrue(self.svc.reserve_inference())
        self.assertEqual(self.state(), ("ok", False, 1))        # busy, not a fault
        self.assertEqual(loadinfo.report(self.svc)["reasons"], ["Die Warteschlange ist voll."])
        self.engine.starting = True
        self.assertEqual(self.state(), ("degraded", False, 1))
        self.svc.begin_drain()
        self.assertEqual(self.state(), ("unavailable", False, 0))


class Throughput(unittest.TestCase):
    def of(self, spans, now):
        t = loadinfo.Tokens()
        t.spans.extend(spans)
        r = t.throughput(now)
        return r["units"], r["busy_s"], r["per_second"]

    def test_replies_that_overlap_count_their_time_once(self):
        self.assertEqual(self.of([(0.0, 1.0), (1.0, 2.0), (1.5, 2.5), (8.0, 9.0)], 10.0), (4, 3.5, 1.1))

    def test_the_last_minute_only(self):
        self.assertEqual(self.of([(0.0, 1.0), (1.0, 5.0)], 62.0), (1, 3.0, 0.3))
        self.assertEqual(self.of([(0.0, 1.0)], 100.0), (0, 0, 0))

    def test_a_token_alone(self):
        self.assertEqual(self.of([(1.0, 1.0)], 2.0), (1, 0.1, 10.0))


if __name__ == "__main__":
    unittest.main()
