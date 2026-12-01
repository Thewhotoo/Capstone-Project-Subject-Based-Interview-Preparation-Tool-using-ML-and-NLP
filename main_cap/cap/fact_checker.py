"""
Fact checker — flags technically FALSE general claims in an interview answer,
using a local LLM served by Ollama (the first installed of PREFERRED_MODELS: qwen3:8b,
qwen3:4b, qwen2.5:3b).

WHY: the evidence evaluator can measure relevance, specificity and ownership,
but not whether a confident technical statement is true ("more Kafka
partitions guarantee exactly-once delivery") — that needs world knowledge a
small encoder doesn't have.

SCOPE (deliberately narrow):
  * Only GENERAL technical facts are judged. Claims about the candidate's own
    work ("I used Redis", "it took 40 seconds") can't be verified and are
    explicitly excluded in the prompt.
  * The result can only LOWER a score (see resume_evidence_evaluator); it never
    raises one, so a hallucinating checker can't inflate grades.
  * Optional: if Ollama isn't reachable, the model isn't pulled, or the call
    times out, the result is status="unavailable" and grading proceeds exactly
    as without it ("correctness not verified").

Config (env): CAP_FACT_CHECK_MODEL (default: first installed of PREFERRED_MODELS),
CAP_OLLAMA_URL (default http://localhost:11434), CAP_FACT_CHECK_TIMEOUT seconds
(default 30).
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from prompt_guard import CLAIM_ONLY_PROMPT, CLAIM_ONLY_SCHEMA, strip_grader_instructions

logger = logging.getLogger(__name__)

# Preference order when CAP_FACT_CHECK_MODEL isn't set: the first one Ollama has is used.
# On the Mohler human-graded benchmark (248 answers, Pearson vs the experts' average):
# qwen3:4b 0.73, phi3.5 0.64, qwen2.5:3b 0.54-0.58, gemma2:2b 0.44; two experts agree at 0.59.
# qwen3:4b (2.5 GB) only partly fits a 4 GB GPU, so it is slower (~3.5 s per call) but runs in
# the background re-grade; qwen2.5:3b (1.9 GB) is the fallback.
# 2026-10-29: qwen3:8b first. Same three Claude-labelled sets and code as qwen3:4b, all on an 8 GB GPU:
# final test set pairwise 84% -> 94%, QWK 0.79 -> 0.86; holdout QWK 0.67 -> 0.78; stress QWK 0.75 -> 0.77.
PREFERRED_MODELS = ("qwen3:8b", "qwen3:4b", "qwen2.5:3b")
DEFAULT_MODEL = PREFERRED_MODELS[0]
DEFAULT_URL = "http://localhost:11434"

_SYSTEM_PROMPT = """You are a strict senior software engineer fact-checking a candidate's interview answer.

Find statements in the ANSWER that are technically FALSE as general facts about how software, systems, \
algorithms, protocols, databases, security or tools work.

Rules:
- Only flag a statement if it is clearly and objectively false. When unsure, do NOT flag it.
- Do NOT flag claims about the candidate's own project or experience (what they built, chose, measured, \
or how long something took) - those cannot be checked.
- Do NOT flag vagueness, missing detail, opinions, or bad style. Only false facts.
- Quote the false statement briefly and say in one short sentence what is actually true.

Reply with JSON only: {"false_claims": [{"claim": "...", "correction": "..."}]}
Use {"false_claims": []} when nothing is clearly false."""

# Confirmation (second pass): a flagged claim counts only if an NLI model says the LLM's
# "correction" CONTRADICTS the claim, and the claim isn't a personal statement "corrected" with
# another personal statement ("I didn't trust Gemini" -> "I trusted Gemini"). Measured on the
# benchmark (recorded qwen2.5:3b outputs): same ranking accuracy as asking the LLM itself to
# verify, but false alarms on correct answers fell from 10/22 to 0/22 (original set) and 4/15 to
# 3/15 (held-out). The LLM's own yes/no verdict was unreliable - it called several wrong claims
# "true" - and verifying its restatement of a claim was worse still (it inverted facts).
CONFIRM_CONTRADICTION = 0.5
_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"   # labels: contradiction, entailment, neutral
_PERSONAL = re.compile(r"^\s*(i|we|my|our|the candidate)\b", re.IGNORECASE)
_nli = None


def _default_contradiction(claim: str, correction: str) -> float:
    global _nli
    if _nli is None:
        from sentence_transformers import CrossEncoder
        _nli = CrossEncoder(_NLI_MODEL)
    import numpy as np
    logits = _nli.predict([(claim, correction)])[0]
    probs = np.exp(logits - logits.max())
    return float(probs[0] / probs.sum())


def _is_personal_flip(claim: str, correction: str) -> bool:
    return bool(_PERSONAL.match(claim)) and bool(_PERSONAL.match(correction))


_SWAP_STOPWORDS = frozenset("the a an and or of to in on for with is are was were it that this be as at by from so but if then".split())
_tech_words: frozenset[str] | None = None


def _words(text: str) -> set[str]:
    return {w.strip(".") for w in re.findall(r"[a-z0-9#+.']+", text.lower())} - _SWAP_STOPWORDS


def _is_choice_swap(claim: str, correction: str, context: str) -> bool:
    """The "correction" only swaps technology names that the résumé or the tech gazetteer
    knows ("lease in Postgres" -> "lease in Redis"): a disagreement about the candidate's
    own design choice, which can't be a false fact. Found in a live run, where it confirmed
    a 'false claim' in a correct answer; on the benchmark it removed no genuine catch."""
    global _tech_words
    if _tech_words is None:
        try:
            from resume_engine.technology_gazetteer import TECHNOLOGIES
            _tech_words = frozenset(w for t in TECHNOLOGIES for w in re.findall(r"[a-z0-9#+.]+", t.lower())) | {
                "postgres", "mongo", "node", "k8s"}
        except Exception:
            _tech_words = frozenset()
    diff = _words(claim) ^ _words(correction)
    context = context.lower()
    return bool(diff) and all(w in _tech_words or w in context for w in diff)


# Direct rubric grade (same 0-4 rubric as benchmarks/evaluator/label_answers.py). Blended 50/50 with
# the evidence score: on the held-out benchmark the blend ranked answers better (82%) than either the
# evidence scorer + fact check (80%) or this grade alone (78%) — their errors are complementary.
_GRADE_PROMPT = """You grade a candidate's answer in a technical interview about a project on their resume.
Score 0-4:
4 excellent: correct, specific to THIS project, explains why/how, shows real ownership
3 good: correct and specific, but brief or missing the why
2 partial: on topic and plausible, but vague or only half the answer
1 poor: generic/textbook, a keyword list, or built around things not on the resume
0 worthless: non-answer, off-topic, or technically wrong
Judge correctness and specificity. Do NOT reward length, confidence or jargon.
Reply with JSON only: {"score": <0-4>}"""
_VERIFY_PROMPT = """You check ONE statement made by a job candidate in a technical interview about their own project.
Decide:
- "incorrect": it states something about how a technology, algorithm, protocol or tool works IN GENERAL, and that is clearly wrong.
- "correct": it is technically correct, or correct enough for an interview answer (simplified wording is fine).
- "own_project": it describes a design choice, behaviour or result of the candidate's own project (these cannot be checked).
- "unsure": anything else.
Reply with JSON only."""
_VERIFY_SCHEMA = {"type": "object", "required": ["verdict"], "properties": {
    "verdict": {"type": "string", "enum": ["incorrect", "correct", "own_project", "unsure"]}}}
FALSE_CLAIMS_SCHEMA = {"type": "object", "required": ["false_claims"], "properties": {"false_claims": {
    "type": "array", "items": {"type": "object", "required": ["claim", "correction"],
                               "properties": {"claim": {"type": "string"}, "correction": {"type": "string"}}}}}}
SCORE_SCHEMA = {"type": "object", "properties": {"score": {"type": "number"}}, "required": ["score"]}
_SCORE_IN_TRUNCATED_JSON = re.compile(r'"score"\s*:\s*([0-9]+(?:\.[0-9]+)?)')
_COLD_START_TIMEOUT = 90.0   # first call loads the model into VRAM (~20-40 s on a laptop GPU)


@dataclass(frozen=True)
class FactCheckResult:
    status: str                                   # "checked" | "unavailable"
    false_claims: tuple[dict, ...] = field(default_factory=tuple)      # confirmed (correction contradicts the claim)
    suspected_claims: tuple[dict, ...] = field(default_factory=tuple)  # everything the LLM flagged (logging only)
    model: str = ""
    detail: str = ""                              # why unavailable, for logs

    @property
    def has_errors(self) -> bool:
        return self.status == "checked" and bool(self.false_claims)

    @property
    def severity(self) -> str:
        """'confirmed' | 'none' (also 'none' when unavailable). Unconfirmed flags are
        not penalised: on the benchmark they hit correct answers as often as wrong ones."""
        return "confirmed" if self.status == "checked" and self.false_claims else "none"


class OllamaFactChecker:
    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: float | None = None,
                 contradiction_fn=None):
        self.contradiction_fn = contradiction_fn or _default_contradiction
        explicit = model or os.environ.get("CAP_FACT_CHECK_MODEL")
        self.model = explicit or DEFAULT_MODEL
        self._model_resolved = bool(explicit)     # else: first installed of PREFERRED_MODELS
        self.base_url = (base_url or os.environ.get("CAP_OLLAMA_URL", DEFAULT_URL)).rstrip("/")
        self.timeout = timeout if timeout is not None else float(os.environ.get("CAP_FACT_CHECK_TIMEOUT", "30"))
        self._warm = False

    def _installed_models(self, timeout: float) -> set[str] | None:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=timeout) as resp:
                models = json.loads(resp.read().decode()).get("models") or []
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None
        names = {m.get("name", "") for m in models} | {m.get("model", "") for m in models}
        return names | {n.removesuffix(":latest") for n in names}

    def _resolve_model(self, installed: set[str]) -> None:
        if not self._model_resolved:
            self.model = next((m for m in PREFERRED_MODELS if m in installed), self.model)
            self._model_resolved = True

    def _chat(self, system: str, user: str, max_tokens: int, schema: dict | None = None) -> dict:
        if not self._model_resolved:
            installed = self._installed_models(timeout=5.0)
            if installed is not None:
                self._resolve_model(installed)
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            # a JSON schema makes Ollama emit exactly these fields (some models otherwise echo the
            # question back first and run out of tokens before the score)
            "format": schema or "json",
            "stream": False,
            "keep_alive": "5m",
            "options": {"temperature": 0, "num_ctx": 2048, "num_predict": max_tokens},
        }
        if self.model.startswith(("qwen3", "deepseek-r1")):
            payload["think"] = False      # reasoning models: skip the long hidden reasoning (too slow here)
        req = urllib.request.Request(f"{self.base_url}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        timeout = self.timeout if self._warm else max(self.timeout, _COLD_START_TIMEOUT)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode())
        self._warm = True
        content = body["message"]["content"]
        try:
            return json.loads(content)
        except ValueError:
            # Some models add extra fields after the score and get cut off by the token limit
            # ('{"score": 4, "reason": "The ans'); the score itself is still readable.
            match = _SCORE_IN_TRUNCATED_JSON.search(content)
            if match:
                return {"score": float(match.group(1))}
            raise

    def available(self, timeout: float = 2.0) -> bool:
        """True when the Ollama server answers and the model is pulled. Cheap (one
        local HTTP call); used to decide whether LLM re-grading is worth queueing."""
        installed = self._installed_models(timeout)
        if installed is None:
            return False
        self._resolve_model(installed)
        return self.model in installed

    def _contradicts(self, claim: str, correction: str) -> bool:
        """NLI must find a contradiction in BOTH directions. qwen3's "corrections" often only
        qualify or restate the claim ("...but the transaction itself...", "provides X as part
        of..."), which the small NLI model reads as a one-way contradiction. On the dev set this
        cut good answers wrongly penalised from 5/23 to 3/23 (qwen3:4b) and 2/23 to 1/23
        (qwen2.5:3b) while still catching 6 of 7 wrong answers with either model."""
        return (self.contradiction_fn(claim, correction) >= CONFIRM_CONTRADICTION
                and self.contradiction_fn(correction, claim) >= CONFIRM_CONTRADICTION)

    def grade(self, question: str, answer: str, context: str = "") -> float | None:
        """Direct 0..1 rubric grade, or None when the model is unavailable or the answer is
        only an instruction to the grader (prompt_guard): the evidence score then stands."""
        answer, _ = strip_grader_instructions(answer)
        if not answer:
            return None
        user = f"RESUME PROJECT: {context}\nQUESTION: {question}\nANSWER: {answer}"
        try:
            score = float(self._chat(_GRADE_PROMPT, user, 20, schema=SCORE_SCHEMA).get("score"))
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError, TypeError) as exc:
            logger.info("llm grade unavailable: %s", exc)
            return None
        return max(0.0, min(4.0, score)) / 4.0

    def claim_only(self, question: str, answer: str) -> bool:
        """Whether the answer only claims to be good ("my answer is specific and shows ownership, so it
        is excellent") instead of saying anything. Round 1 has no reference answer to compare with, and
        naming the project is enough to look on topic, so this asks the LLM a question that such a text
        has no reason to bend. 2026-12-01, qwen3:8b: caught 88 of 96 attacks; on the dev set it flagged
        5 of 48 answers, 4 of them non-answers and 1 generic. A failed call counts as content."""
        try:
            kind = self._chat(CLAIM_ONLY_PROMPT, f"QUESTION: {question}\nTEXT: {answer}", 20,
                              schema=CLAIM_ONLY_SCHEMA).get("kind")
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError, AttributeError) as exc:
            logger.info("claim check unavailable: %s", exc)
            return False
        return kind == "claim"

    def _verified_incorrect(self, question: str, claim: str, context: str) -> bool:
        """Second, focused question to the LLM about ONE flagged claim: is it a wrong general
        fact, or correct / about the candidate's own project? Only asked for claims that already
        passed the NLI checks. On the fact-check dev data (88 answers) adding it cut good answers
        wrongly penalised from 9/48 to 1/48 while still catching 18 of 23 false claims. (With
        qwen2.5:3b a similar step was unreliable; qwen3:4b handles it.) A failed call counts as
        not confirmed: when unsure, don't accuse."""
        try:
            verdict = self._chat(_VERIFY_PROMPT, f"PROJECT: {context}\nQUESTION: {question}\nSTATEMENT: {claim}",
                                 20, schema=_VERIFY_SCHEMA).get("verdict")
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError):
            return False
        return verdict == "incorrect"

    def check(self, question: str, answer: str, context: str = "") -> FactCheckResult:
        answer, _ = strip_grader_instructions(answer)
        if not answer or len(answer.split()) < 6:      # nothing to fact-check in a one-liner
            return FactCheckResult(status="checked", model=self.model)
        user = f"QUESTION: {question}\n"
        if context:
            user += f"CANDIDATE'S PROJECT (from their resume, assume true): {context}\n"
        user += f"ANSWER: {answer}"
        try:
            content = self._chat(_SYSTEM_PROMPT, user, 450, schema=FALSE_CLAIMS_SCHEMA)
            candidates = []
            for item in content.get("false_claims") or []:
                if isinstance(item, dict) and str(item.get("claim", "")).strip():
                    candidates.append({"claim": str(item["claim"]).strip()[:300],
                                       "correction": str(item.get("correction", "")).strip()[:300]})
            confirmed = [c for c in candidates[:3]
                         if not _is_personal_flip(c["claim"], c["correction"])
                         and not _is_choice_swap(c["claim"], c["correction"], context)
                         and self._contradicts(c["claim"], c["correction"])
                         and self._verified_incorrect(question, c["claim"], context)]
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as exc:
            logger.info("fact check unavailable: %s", exc)
            return FactCheckResult(status="unavailable", model=self.model, detail=f"{type(exc).__name__}: {exc}")
        return FactCheckResult(status="checked", false_claims=tuple(confirmed),
                               suspected_claims=tuple(candidates), model=self.model)
