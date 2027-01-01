"""GET /v1/load: how loaded the server is, for a monitor (the fork's addition).

engine-q35/serve_qwen4.py copies this file into Strata's serve/.  Only numbers and fixed texts: no prompts, answers, request ids
or paths.

  Tokens   when the engine's tokens came, for the throughput of the last WINDOW_S seconds.  add() is one append to a deque, which
           is atomic in CPython: no lock on the token path
  report   the response: requests, batch slots, state, throughput
"""
import collections
import datetime
import time

WINDOW_S = 60
KEEP = 131072           # tokens kept: 60 s at over 2,000 tok/s


class Tokens:
    def __init__(self):
        self.spans = collections.deque(maxlen=KEEP)     # (the reply's previous token, this one), time.monotonic()

    def add(self, since=None):
        """A token came; `since`: what the reply's previous token returned (None: the first one).  Returns now."""
        now = time.monotonic()
        self.spans.append((now if since is None else since, now))
        return now

    def throughput(self, now=None):
        """units: tokens of the last WINDOW_S seconds.  busy_s: the wall time in that window in which at least one reply
        was writing (overlaps counted once).  per_second: units / busy_s."""
        now = time.monotonic() if now is None else now
        start = now - WINDOW_S
        spans = []
        for since, at in reversed(self.spans.copy()):
            if at > start:
                spans.append((max(since, start), at))
            elif at < start - 1:        # appended as they came (threads cross by microseconds): the rest is older
                break
        busy, end = 0.0, start
        for since, at in sorted(spans):
            if at > end:
                busy += at - max(since, end)
                end = at
        units = len(spans)
        # tokens without a measurable time between them (one-token replies) still count as work
        busy = max(round(busy, 1), 0.1) if units else 0
        return {"unit": "tokens", "window_s": WINDOW_S, "units": units, "busy_s": busy,
                "per_second": round(units / busy, 1) if units else 0}


def report(svc):
    engine = svc.engine
    with svc.status_lock:
        # admission is reserved for a generation request from its POST to its last byte, waiting or not
        active = svc.admission_reserved
        # a request's row: "queued" (the one turn), "waiting" (a batch slot), then "admitted" / "reading"
        queued = sum(row.get("state") in ("queued", "waiting") for row in svc.terminal_requests.values())
        draining, limit = svc.draining, svc.admission_limit()
    loaded = svc.loaded()
    slots = int(getattr(engine, "batch", 0) or 0)
    if not slots and not loaded:            # not started yet ("lazy_load"): what the config asks for
        slots = int(getattr(svc, "requested_slots", 0) or 0)
    slots = max(1, slots)

    status, accepting, reasons = "ok", True, []
    if draining:
        status, accepting, reasons = "unavailable", False, ["Der Server wird beendet."]
    elif getattr(engine, "starting", False):
        status, reasons = "degraded", ["Das Modell wird geladen."]
    elif not loaded and not getattr(engine, "unloaded", False):     # unloaded (idle, asked for): the next request loads it
        # every request tries the start again, so the server still accepts one after a start that failed
        status = "degraded"
        if getattr(engine, "max_context", None) == 0:               # a start that never said READY
            reasons = ["Der letzte Start des Modells ist fehlgeschlagen; die nächste Anfrage versucht es erneut."]
        else:
            reasons = ["Das Modell wurde beendet und wird mit der nächsten Anfrage neu gestartet."]
    if accepting and limit is not None and active >= limit:      # busy, not a fault: the status stays
        accepting = False
        reasons.append("Die Warteschlange ist voll.")

    if not loaded:
        queued = active                     # every accepted request waits for the model
    queued = min(queued, active)
    max_requests = 0 if status == "unavailable" else slots
    return {"service": "llm", "status": status, "accepting": accepting,
            "active_requests": active, "queued_requests": queued,
            "max_requests": max_requests, "available_requests": max(0, max_requests - active),
            "hard_limit": None, "requests_per_instance": None, "instances": None,
            "reasons": reasons, "throughput": svc.load_tokens.throughput(),
            "measured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
