#!/usr/bin/env python3
"""PSLE Chinese Oral Practice — FastAPI backend with Ollama + Gemma 4 native audio."""

import json
import re
import base64
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel

app = FastAPI(title="PSLE Chinese Oral Practice")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

OLLAMA = "http://localhost:11434"
DEFAULT_MODEL = "gemma4:e4b"

# Audio-capable Gemma 4 variants (use native audio path for these)
AUDIO_CAPABLE = {"gemma4:e4b", "gemma4:e2b", "gemma4e:e4b", "gemma4e:e2b"}


class GenerateReq(BaseModel):
    mode: str = "朗读"   # "朗读" | "对话"
    level: str = "P5"
    model: str = DEFAULT_MODEL
    topic: str = ""


class FeedbackReq(BaseModel):
    """Text-based feedback (fallback when no audio captured)."""
    mode: str
    passage: str
    transcription: str
    question: str = ""
    model: str = DEFAULT_MODEL


class AudioFeedbackReq(BaseModel):
    """Native audio feedback — Gemma 4 transcribes and evaluates in one pass."""
    mode: str
    passage: str
    question: str = ""
    audio_b64: str           # base64-encoded WebM/Opus audio from MediaRecorder
    audio_mime: str = "audio/webm"
    model: str = DEFAULT_MODEL


async def ollama_chat(model: str, system: str, user_text: str,
                      audio_b64: str | None = None) -> str:
    user_msg: dict = {"role": "user", "content": user_text}
    # Gemma 4 E4B/E2B accept audio in the same "images" field used for vision
    if audio_b64:
        user_msg["images"] = [audio_b64]

    messages = [{"role": "system", "content": system}, user_msg]

    async with httpx.AsyncClient(timeout=180.0) as client:
        r = await client.post(f"{OLLAMA}/api/chat", json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.6, "top_p": 0.9},
        })
        r.raise_for_status()
        return r.json()["message"]["content"]


def parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"\s*```\s*$", "", raw, flags=re.MULTILINE)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    return json.loads(m.group() if m else raw)


@app.get("/api/models")
async def list_models():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{OLLAMA}/api/tags")
            r.raise_for_status()
            names = [m["name"] for m in r.json().get("models", [])]
            return {"models": names or [DEFAULT_MODEL], "audio_capable": list(AUDIO_CAPABLE)}
    except Exception:
        return {"models": [DEFAULT_MODEL], "audio_capable": list(AUDIO_CAPABLE)}


@app.get("/api/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{OLLAMA}/api/tags")
            return {"ollama": r.status_code == 200}
    except Exception:
        return {"ollama": False}


@app.post("/api/generate")
async def generate(req: GenerateReq):
    level_desc = {
        "P3": "Primary 3 (age 9) — very simple words, short sentences",
        "P4": "Primary 4 (age 10) — simple to moderate vocabulary",
        "P5": "Primary 5 (age 11) — intermediate vocabulary",
        "P6": "Primary 6 (age 12) — PSLE-level vocabulary",
    }.get(req.level, "Primary 5 (age 11)")

    topic_hint = f" Suggested topic: {req.topic}." if req.topic else ""

    system = (
        "You are a Singapore MOE PSLE Chinese Oral examiner. "
        "Generate age-appropriate, culturally relevant Chinese content for Singapore students. "
        "Output ONLY valid JSON — no markdown fences, no extra text."
    )

    if req.mode == "朗读":
        prompt = f"""Generate a 朗读短文 passage for a {level_desc} Singapore student.{topic_hint}

Return ONLY this JSON:
{{
  "type": "朗读",
  "title": "Title in Chinese (4-8 characters)",
  "content": "Continuous prose passage, 80-110 Chinese characters, proper punctuation。",
  "pinyin": "Space-separated pinyin with tone marks, one syllable per character. Use | for paragraph breaks.",
  "vocabulary": [
    {{"word": "2-4 char key word", "pinyin": "pīn yīn", "meaning": "English meaning"}}
  ],
  "tip": "One concise English reading tip for this passage"
}}"""
    else:
        prompt = f"""Generate a 看图说话 scenario for a {level_desc} Singapore student.{topic_hint}
Describe a vivid, relatable everyday Singapore scene (no actual image available).

Return ONLY this JSON:
{{
  "type": "对话",
  "title": "Scenario title in Chinese (4-10 characters)",
  "scene": "2-3 sentence scene description in Chinese, proper punctuation。",
  "scene_pinyin": "Space-separated pinyin for scene, one syllable per character",
  "questions": [
    {{"question": "Q1 in Chinese？", "pinyin": "pinyin for Q1", "hint": "English hint"}},
    {{"question": "Q2 in Chinese？", "pinyin": "pinyin for Q2", "hint": "English hint"}},
    {{"question": "Q3 in Chinese？", "pinyin": "pinyin for Q3", "hint": "English hint"}}
  ]
}}"""

    try:
        raw = await ollama_chat(req.model, system, prompt)
        return parse_json(raw)
    except httpx.ConnectError:
        raise HTTPException(503, "Ollama is not running. Start it with: ollama serve")
    except json.JSONDecodeError:
        raise HTTPException(500, "Model returned invalid JSON — try again or switch models.")
    except Exception as e:
        raise HTTPException(500, str(e))


def _score_schema(mode: str) -> tuple[str, str]:
    """Return (score_fields, extra_fields) for the given mode."""
    if mode == "朗读":
        scores = '{"pronunciation": 1-5, "fluency": 1-5, "expression": 1-5, "accuracy": 1-5}'
        extra  = '"sounds_to_practice": ["specific Mandarin sound/tone to practise"],'
    else:
        scores = '{"relevance": 1-5, "vocabulary": 1-5, "grammar": 1-5, "expression": 1-5}'
        extra  = ('"sample_answer": "Model answer in Chinese 20-40 chars",'
                  '"sample_pinyin": "Pinyin for sample answer",')
    return scores, extra


def _eval_prompt(mode: str, passage: str, question: str,
                 transcription: str | None, has_audio: bool) -> str:
    label = "朗读" if mode == "朗读" else "看图说话"
    scores, extra = _score_schema(mode)
    source_note = (
        "The attached audio contains the student speaking Mandarin. "
        "First transcribe what they said accurately, then evaluate."
        if has_audio else
        f"Student said (auto-transcribed): {transcription or '(no speech detected)'}"
    )
    q_line = f"\nQuestion asked: {question}" if question else ""
    return f"""Evaluate this student's {label} performance.

{"Passage" if mode == "朗读" else "Scene"}: {passage}{q_line}
{source_note}

Return ONLY this JSON:
{{
  "transcription": "What the student actually said in Chinese characters (your transcription if audio provided, else repeat the given transcription)",
  "scores": {scores},
  "overall": "2-3 sentence encouraging comment in English",
  "strengths": ["strength 1", "strength 2"],
  "improvements": [
    {{"tip": "improvement tip in English", "example": "Chinese example or empty string"}}
  ],
  {extra}
  "cheer": "Short motivating phrase in Chinese for the child, 6-14 characters"
}}"""


@app.post("/api/feedback-audio")
async def feedback_audio(req: AudioFeedbackReq):
    """Gemma 4 native audio path — model transcribes + evaluates in one call."""
    system = (
        "You are an encouraging Singapore PSLE Chinese Oral examiner with perfect Mandarin. "
        "You receive audio of a student speaking Mandarin and evaluate their oral performance. "
        "Be warm, specific, and constructive — students are aged 9-12. "
        "Output ONLY valid JSON — no markdown fences, no extra text."
    )
    prompt = _eval_prompt(req.mode, req.passage, req.question,
                          transcription=None, has_audio=True)
    try:
        raw = await ollama_chat(req.model, system, prompt, audio_b64=req.audio_b64)
        return parse_json(raw)
    except httpx.ConnectError:
        raise HTTPException(503, "Ollama is not running.")
    except json.JSONDecodeError:
        raise HTTPException(500, "Model returned invalid JSON — try again.")
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 500:
            # Gemma 4 audio inference can crash intermittently (issue #15333)
            raise HTTPException(502,
                "Gemma 4 audio inference crashed (known intermittent issue). "
                "Please try again — it usually works on retry.")
        raise HTTPException(500, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/feedback")
async def feedback(req: FeedbackReq):
    """Text-based fallback — works with any model."""
    system = (
        "You are an encouraging Singapore PSLE Chinese Oral examiner. "
        "Be warm, specific, and constructive. Students are aged 9-12. "
        "Output ONLY valid JSON — no markdown fences, no extra text."
    )
    prompt = _eval_prompt(req.mode, req.passage, req.question,
                          transcription=req.transcription, has_audio=False)
    try:
        raw = await ollama_chat(req.model, system, prompt)
        return parse_json(raw)
    except httpx.ConnectError:
        raise HTTPException(503, "Ollama is not running.")
    except json.JSONDecodeError:
        raise HTTPException(500, "Model returned invalid JSON — try again.")
    except Exception as e:
        raise HTTPException(500, str(e))


# Static files must be mounted last
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
