"""Vertex AI (Gemini) client with exponential backoff + full jitter and stall logging.

Runs in the LLM environment (google-genai), see docs/SETUP.md.
Credentials: a service-account JSON (path passed in, never logged or copied).

Several keys (accounts) can be given: each attempt goes to the live account with the fewest
calls in flight, so they are used in parallel. An account whose billing is exhausted or
disabled (403/402 or a billing message) is marked dead and the attempt moves to the next one
without waiting; when all are dead the call raises BudgetExceeded. Ledger lines carry the
account label (the first 12 characters of the project id), never the key.

Every call appends one JSON line to `call_log` (if given): model, attempts, retries with
their status and wait, total stall seconds, latency, token usage. Transient errors
(429, 500, 502, 503, 504, deadline/connection errors) are retried, as is the
intermittent 403 in ELIGIBILITY_RETRY; others raise.
"""
import json, os, random, threading, time

from google import genai
from google.genai import types, errors
from google.oauth2 import service_account

from paths import EXPERIMENTS

TRANSIENT = {429, 500, 502, 503, 504}


PRICES = {"gemini-4-neon": (3.00, 15.00)}          # USD per million input / output tokens
LEDGER = str(EXPERIMENTS / "llm_spend.jsonl")


class BudgetExceeded(RuntimeError):
    pass


def spent_usd(ledger=LEDGER):
    if not os.path.exists(ledger):
        return 0.0
    return sum(json.loads(l).get("usd", 0.0) for l in open(ledger) if l.strip())


def _cost(model, prompt_tok, out_tok, thought_tok):
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return ((prompt_tok or 0) * pin + ((out_tok or 0) + (thought_tok or 0)) * pout) / 1e6
SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]


BILLING_WORDS = ("spend cap", "billing", "credit", "prepay", "payment", "account is closed", "account_closed",
                 "consumer_suspended", "suspended")
NON_GLOBAL = 1.10                # price factor of the us and eu addresses (cloud.google.com/model-garden/pricing)
REVIVE_S = 1800
PRICE_TIER_TOKENS = 200_000      # Gemini bills long prompts above this at a higher rate (not modelled)


ELIGIBILITY_RETRY = "eligible paid billing account"


def is_eligibility_refusal(code, msg):
    return code == 403 and ELIGIBILITY_RETRY in (msg or "").lower()


def is_billing_error(code, msg):
    m = (msg or "").lower()
    if is_eligibility_refusal(code, msg):
        return False
    return code == 402 or (code in (400, 403) and any(w in m for w in BILLING_WORDS))


def is_capped(rec):
    """True if the call stopped at the output-token limit (no answer or a truncated one)."""
    return str(rec.get("finish") or "").endswith("MAX_TOKENS")


class VertexLLM:
    def __init__(self, key_path, model="gemini-4-neon", location="global", call_log=None,
                 max_retries=8, base_delay=2.0, max_delay=90.0, timeout_s=1800,
                 max_budget_usd=None, reserve_usd=1.5, thinking_level=None, max_429_stall_s=None,
                 ledger=LEDGER, run_tag=""):
        # google-genai sends this timeout to the server as the request deadline; a value too
        # short for a long reasoning run ends it with 504 DEADLINE_EXCEEDED.
        # key_path: one service-account JSON path or a list of them (used in parallel, see top).
        # VERTEX_LOCATION overrides the address (Neon: global, us, eu).
        location = os.environ.get("VERTEX_LOCATION") or location
        self.location = location
        self.accounts = []
        for kp in ([key_path] if isinstance(key_path, (str, os.PathLike)) else list(key_path)):
            creds = service_account.Credentials.from_service_account_file(kp, scopes=SCOPES)
            project = json.load(open(kp))["project_id"]
            self.accounts.append(dict(label=project[:12], dead=None, dead_t=0.0, inflight=0, n=0,
                                      client=genai.Client(vertexai=True, project=project, location=location,
                                                          credentials=creds,
                                                          http_options=types.HttpOptions(timeout=timeout_s * 1000))))
        self.client = self.accounts[0]["client"]
        self._acct_lock = threading.Lock()
        self.model, self.call_log = model, call_log
        self.max_retries, self.base_delay, self.max_delay = max_retries, base_delay, max_delay
        self.max_budget_usd, self.reserve_usd = max_budget_usd, reserve_usd
        self.thinking_level, self.max_429_stall_s = thinking_level, max_429_stall_s
        self.ledger, self.run_tag = ledger, run_tag
        self._budget_lock = threading.Lock()
        self._in_flight = 0

    def _charge(self, rec):
        """Append one ledger line (shared by all runs; concurrent appends of single lines are safe)."""
        u = rec.get("usage") or {}
        usd = _cost(self.model, u.get("prompt"), u.get("output"), u.get("thoughts"))
        if self.location != "global":
            usd *= NON_GLOBAL                     # us / eu cost 10% more than global
        rec["usd"] = round(usd, 5)
        os.makedirs(os.path.dirname(self.ledger), exist_ok=True)
        with open(self.ledger, "a") as f:
            f.write(json.dumps(dict(t=time.time(), model=self.model, run=self.run_tag, tag=rec.get("tag"),
                                    acct=rec.get("acct"), loc=self.location,
                                    prompt=u.get("prompt"), output=u.get("output"),
                                    thoughts=u.get("thoughts"), usd=rec["usd"], ok=rec["ok"],
                                    attempts=rec["attempts"])) + "\n")
        total = spent_usd(self.ledger)
        if (u.get("prompt") or 0) > PRICE_TIER_TOKENS:
            print(f"[vertex] WARNING {rec.get('tag')}: prompt {u.get('prompt')} tokens > {PRICE_TIER_TOKENS}: "
                  "billed at the long-context rate, which the ledger under-counts", flush=True)
        print(f"[spend] {rec.get('tag')} [{rec.get('acct')}]: ${usd:.3f} (in {u.get('prompt')}, out {u.get('output')}, "
              f"thought {u.get('thoughts')}); cumulative ${total:.2f}"
              + (f" of ${self.max_budget_usd:.0f} budget" if self.max_budget_usd else ""), flush=True)

    def _reserve_budget(self, tag):
        with self._budget_lock:
            if self.max_budget_usd is not None:
                total = spent_usd(self.ledger)
                reserve = (self._in_flight + 1) * self.reserve_usd
                if total + reserve > self.max_budget_usd:
                    raise BudgetExceeded(f"budget stop before {tag}: spent ${total:.2f} + reserve "
                                         f"${reserve:.2f} > ${self.max_budget_usd}")
            self._in_flight += 1

    def _log(self, rec):
        if self.call_log:
            with open(self.call_log, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def _pick_account(self, tag):
        with self._acct_lock:
            now = time.time()
            for a in self.accounts:
                if a["dead"] and now - a["dead_t"] > REVIVE_S:
                    print(f"[vertex] {tag}: retrying account {a['label']} ({REVIVE_S / 60:.0f} min after it failed)", flush=True)
                    a["dead"] = None
            live = [a for a in self.accounts if not a["dead"]]
            if not live:
                raise BudgetExceeded(f"all accounts dead before {tag}: " +
                                     "; ".join(f"{a['label']}: {a['dead']}" for a in self.accounts))
            a = min(live, key=lambda a: (a["inflight"], a["n"]))
            a["inflight"] += 1; a["n"] += 1
            return a

    def _release(self, a):
        with self._acct_lock:
            a["inflight"] -= 1

    def _stream(self, client, prompt, cfg, tag, t0):
        """Streamed call: thought summaries keep the connection alive, so the read timeout
        only fires on a real stall. Returns (answer_text, last_chunk, stream_stats)."""
        text, last, n, first, max_gap, t_last, t_print = [], None, 0, None, 0.0, t0, t0
        for ch in client.models.generate_content_stream(model=self.model, contents=prompt, config=cfg):
            now = time.time(); n += 1
            first = first if first is not None else now - t0
            max_gap = max(max_gap, now - t_last); t_last = now; last = ch
            for c in ch.candidates or []:
                for part in (c.content.parts if c.content and c.content.parts else []):
                    if part.text and not getattr(part, "thought", False):
                        text.append(part.text)
            if now - t_print > 60:
                print(f"[vertex] {tag} streaming {now - t0:.0f}s, {n} chunks, "
                      f"{sum(map(len, text))} answer chars", flush=True); t_print = now
        return "".join(text), last, dict(chunks=n, first_chunk_s=round(first or 0, 1), max_gap_s=round(max_gap, 1))

    def generate(self, prompt, system=None, temperature=1.0, tag="", max_resamples=0):
        """Returns (text, record). Raises after max_retries transient failures.

        Thinking and answer share one output limit (65,536 tokens for gemini-4-neon). A call that
        hits it is drawn again with the same prompt and settings, up to max_resamples times. Every
        attempt is charged; the capped ones are listed in record["capped"] and included in
        record["usd_total"]."""
        self._reserve_budget(tag)
        try:
            text, rec = self._generate(prompt, system, temperature, tag)
            capped = []
            while is_capped(rec) and len(capped) < max_resamples:
                if self.max_budget_usd is not None and spent_usd(self.ledger) + self.reserve_usd > self.max_budget_usd:
                    print(f"[vertex] {tag}: answer capped, budget leaves no room to resample", flush=True)
                    break
                capped.append(dict(finish=rec.get("finish"), usage=rec.get("usage"), usd=rec.get("usd"),
                                   latency_s=rec.get("latency_s"), answer_chars=len(text)))
                print(f"[vertex] {tag}: output limit reached ({len(text)} answer chars); "
                      f"resample {len(capped)}/{max_resamples}", flush=True)
                text, rec = self._generate(prompt, system, temperature, f"{tag}/resample{len(capped)}")
            if capped:
                rec["capped"] = capped
            rec["usd_total"] = round((rec.get("usd") or 0) + sum(c["usd"] or 0 for c in capped), 5)
            return text, rec
        finally:
            with self._budget_lock:
                self._in_flight -= 1

    def _generate(self, prompt, system, temperature, tag):
        tc = dict(include_thoughts=True)
        if self.thinking_level:
            tc["thinking_level"] = self.thinking_level
        cfg = types.GenerateContentConfig(temperature=temperature, system_instruction=system,
                                          thinking_config=types.ThinkingConfig(**tc))
        stall_429 = 0.0
        rec = dict(tag=tag, model=self.model, t_start=time.time(), retries=[], stall_s=0.0)
        attempt = 0
        while True:
            t0 = time.time()
            acct = self._pick_account(tag)
            rec["acct"] = acct["label"]
            try:
                try:
                    text, r, stats = self._stream(acct["client"], prompt, cfg, tag, t0)
                finally:
                    self._release(acct)
                if r is None:
                    raise RuntimeError("Vertex returned an empty stream")
            except errors.APIError as e:
                code = getattr(e, "code", None)
                if is_billing_error(code, str(e)):
                    with self._acct_lock:
                        acct["dead"], acct["dead_t"] = f"{code} {str(e)[:160]}", time.time()
                    print(f"[vertex] {tag}: account {acct['label']} DEPLETED/BILLING ({code} {str(e)[:120]}); "
                          "moving to the next account", flush=True)
                    rec["retries"].append(dict(attempt=attempt + 1, acct=acct["label"], error=f"billing {code}", wait_s=0))
                    continue                       # no wait, no attempt used; raises when all are dead
                transient = code in TRANSIENT or is_eligibility_refusal(code, str(e))
                err = f"{code} {str(e)[:200]}"
            except Exception as e:                         # network / deadline
                transient, err = True, f"{type(e).__name__}: {str(e)[:200]}"
            else:
                u = r.usage_metadata
                rec.update(attempts=attempt + 1, latency_s=round(time.time() - t0, 2), stream=stats,
                           ok=True, model_version=getattr(r, "model_version", None),   # what the alias resolved to
                           finish=str(r.candidates[0].finish_reason) if r.candidates else None,
                           usage=dict(prompt=getattr(u, "prompt_token_count", None),
                                      output=getattr(u, "candidates_token_count", None),
                                      thoughts=getattr(u, "thoughts_token_count", None),
                                      total=getattr(u, "total_token_count", None)))
                with self._budget_lock:
                    self._charge(rec)
                self._log(rec)
                return text, rec
            if not transient or attempt == self.max_retries or (
                    self.max_429_stall_s and err.startswith("429") and stall_429 > self.max_429_stall_s):
                rec.update(attempts=attempt + 1, ok=False, error=err)
                with self._budget_lock:
                    self._charge(rec)
                self._log(rec)
                raise RuntimeError(f"Vertex call failed ({tag}): {err}")
            wait = random.uniform(0, min(self.max_delay, self.base_delay * 2 ** attempt))  # full jitter
            rec["retries"].append(dict(attempt=attempt + 1, acct=acct["label"], error=err, wait_s=round(wait, 2)))
            rec["stall_s"] = round(rec["stall_s"] + wait + (time.time() - t0), 2)
            if err.startswith("429"):
                stall_429 += wait + (time.time() - t0)
            print(f"[vertex] {tag} transient error ({err[:80]}); retry {attempt + 1}/{self.max_retries} "
                  f"in {wait:.1f}s, stalled {rec['stall_s']:.0f}s so far", flush=True)
            time.sleep(wait)
            attempt += 1
