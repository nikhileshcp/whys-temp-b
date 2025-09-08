# apps-v0/whys-v0-worker/main.py
import os, io, json, uuid, time, warnings, subprocess, tempfile, re
from typing import List, Tuple, Dict, Any, Optional
from datetime import datetime, timezone
from audio_decode import decode_m4a_to_pcm_f32
warnings.filterwarnings("ignore")
import soundfile as sf
# 3rd-party deps
import boto3
import redis
import psycopg
import numpy as np
from faster_whisper import WhisperModel

# Optional diarization
try:
    from pyannote.audio import Pipeline as PyannotePipeline
    import torch
    _HAS_PYANNOTE = True
except Exception:
    _HAS_PYANNOTE = False

# LLM (summary + extraction)
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

# ----------------------------
# Env & clients
# ----------------------------
DB_URL         = os.environ["DATABASE_URL"]          # e.g., postgres://...?...&sslmode=require
REDIS_URL      = os.environ["REDIS_URL"]
INGEST_LIST    = os.environ.get("INGEST_LIST_KEY", "whys:jobs")

S3_REGION      = os.environ["S3_REGION"]
S3_BUCKET      = os.environ["S3_BUCKET"]
S3_ACCESS_KEY  = os.environ.get("S3_ACCESS_KEY")     # optional if using instance role
S3_SECRET_KEY  = os.environ.get("S3_SECRET_KEY")     # optional if using instance role

DEVICE         = os.environ.get("DEVICE", "cpu")     # "cpu" | "cuda"
COMPUTE_TYPE   = os.environ.get("COMPUTE_TYPE", "int8")
WHISPER_DETECT_MODEL = os.environ.get("WHISPER_DETECT_MODEL", "small")
WHISPER_EN_MODEL     = os.environ.get("WHISPER_EN_MODEL", "h2oai/faster-whisper-large-v3-turbo")
WHISPER_OTHER_MODEL  = os.environ.get("WHISPER_OTHER_MODEL", "medium")
LANG_CONF_THR  = float(os.environ.get("LANG_CONF_THR", "0.85"))

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
SUMMARY_MODEL  = os.environ.get("SUMMARY_MODEL", "gpt-5-mini")

HUGGINGFACE_TOKEN = os.environ.get("HUGGINGFACE_TOKEN")  # enables diarization if present

# Redis
r = redis.Redis.from_url(REDIS_URL, decode_responses=True)

# S3 client (prefer instance role if keys not provided)
if S3_ACCESS_KEY and S3_SECRET_KEY:
    s3 = boto3.client(
        "s3",
        region_name=S3_REGION,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
    )
else:
    s3 = boto3.client("s3", region_name=S3_REGION)

# OpenAI
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# ----------------------------
# SQL (Neon schema)
# ----------------------------
SQL_UPSERT_SESSION_FROM_JOB = """
INSERT INTO sessions (id, user_id, title, started_at, audio_file_url, status, kind)
VALUES (%s, %s, %s, %s, %s, 'processing', 'batch')
ON CONFLICT (id) DO UPDATE
SET audio_file_url = EXCLUDED.audio_file_url,
    status = 'processing'
RETURNING id
"""
SQL_UPDATE_SESSION_READY = "UPDATE sessions SET status = 'ready', ended_at = now() WHERE id = %s"
SQL_FIND_FILE_BY_S3      = "SELECT id FROM files WHERE s3_key = %s LIMIT 1"
SQL_UPDATE_FILE_STATUS   = "UPDATE files SET status = 'processed', updated_at = now() WHERE id = %s"

SQL_INSERT_ASR_RUN       = "INSERT INTO asr_runs (id, session_id, kind, status, params, started_at) VALUES (%s, %s, 'batch_whisper', 'running', %s, now())"
SQL_COMPLETE_ASR_RUN     = "UPDATE asr_runs SET status = 'completed', finished_at = now() WHERE id = %s"
SQL_FAIL_ASR_RUN         = "UPDATE asr_runs SET status = 'failed', finished_at = now() WHERE id = %s"

SQL_INSERT_TRANSCRIPT    = """
INSERT INTO transcripts (id, session_id, text, language, word_count)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (session_id) DO UPDATE
SET text = EXCLUDED.text,
    language = EXCLUDED.language,
    word_count = EXCLUDED.word_count,
    created_at = transcripts.created_at
RETURNING id
"""
SQL_INSERT_SEGMENT       = "INSERT INTO segments (id, session_id, start_time, end_time, speaker_label, text) VALUES (%s, %s, %s, %s, %s, %s)"

# NEW columnar tables (no JSON):
SQL_INSERT_SUMMARY = """
INSERT INTO summaries (id, session_id, summary_text, model, language, confidence)
VALUES (%s, %s, %s, %s, %s, %s)
"""

SQL_INSERT_TODO = """
INSERT INTO todos (id, session_id, owner, speaker_label, task, due_at, status, model, language, confidence, sort_order)
VALUES (%s, %s, %s, %s, %s, %s, 'open', %s, %s, %s, %s)
"""

SQL_INSERT_BLINDSPOT = """
INSERT INTO blindspots (id, session_id, start_time, end_time, speaker_label, label, evidence, score, model, language, confidence)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

# (Optional) events for future timeline; enable by env if desired
ENABLE_EVENTS = os.environ.get("ENABLE_EVENTS", "false").lower() == "true"
if ENABLE_EVENTS:
    SQL_INSERT_EVENT = """
    INSERT INTO events (id, session_id, kind, start_time, end_time, title, description, severity, related_id, payload)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

# ----------------------------
# Diarization (optional)
# ----------------------------
_pyannote_pipe = None

def _load_diarization():
    global _pyannote_pipe
    if not _HAS_PYANNOTE:
        print("pyannote.audio not installed – diarization disabled")
        return None
    if not HUGGINGFACE_TOKEN:
        print("HUGGINGFACE_TOKEN missing – diarization disabled")
        return None
    if _pyannote_pipe is None:
        try:
            print("Loading diarization model…")
            _pyannote_pipe = PyannotePipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=HUGGINGFACE_TOKEN,
            )
            print("Diarization model loaded")
        except Exception as e:
            print(f"Diarization load failed: {e}")
            return None
    return _pyannote_pipe

def diarize_waveform(audio_f32_mono: np.ndarray, sr: int) -> List[Tuple[float, float, str]]:
    pipe = _load_diarization()
    if pipe is None:
        return []
    try:
        wf = torch.from_numpy(audio_f32_mono).unsqueeze(0)  # (1, T)
        diarization = pipe({"waveform": wf, "sample_rate": sr})
        out = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            out.append((float(turn.start), float(turn.end), str(speaker)))
        out.sort(key=lambda x: x[0])
        return out
    except Exception as e:
        print(f"Waveform diarization failed ({e}); falling back to temp WAV…")
        # Fallback: write a single temp WAV then run diarization on path
        try:
            import soundfile as sf
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = tf.name
            sf.write(tmp_wav, audio_f32_mono, sr)
            diarization = pipe(tmp_wav)
            out = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                out.append((float(turn.start), float(turn.end), str(speaker)))
            out.sort(key=lambda x: x[0])
            try:
                os.remove(tmp_wav)
            except Exception:
                pass
            return out
        except Exception as e2:
            print(f"Diarization fallback failed: {e2}")
            return []

# ----------------------------
# Whisper model caches
# ----------------------------
_det_model = None
_asr_en = None
_asr_other = None

def get_det_model():
    global _det_model
    if _det_model is None:
        _det_model = WhisperModel(WHISPER_DETECT_MODEL, device=DEVICE, compute_type="int8")
    return _det_model

def get_asr(model_id: str):
    global _asr_en, _asr_other
    if model_id == WHISPER_EN_MODEL:
        if _asr_en is None:
            _asr_en = WhisperModel(WHISPER_EN_MODEL, device=DEVICE, compute_type=COMPUTE_TYPE)
        return _asr_en
    else:
        if _asr_other is None:
            _asr_other = WhisperModel(WHISPER_OTHER_MODEL, device=DEVICE, compute_type=COMPUTE_TYPE)
        return _asr_other

# ----------------------------
# ffmpeg helpers (in-memory decode)
# ----------------------------
# def decode_audio_bytes_to_wav(audio_bytes: bytes) -> bytes:
#     try:
#         print("[DEBUG] Starting FFmpeg decode from .m4a to .wav")

#         result = subprocess.run(
#             [
#                 "ffmpeg",
#                 "-hide_banner",
#                 "-loglevel", "error",
#                 "-f", "mp4",             # Treat m4a as mp4 container
#                 "-i", "pipe:0",          # Input from stdin
#                 "-f", "wav",             # Output format
#                 "pipe:1"                 # Output to stdout
#             ],
#             input=audio_bytes,
#             stdout=subprocess.PIPE,
#             stderr=subprocess.PIPE,
#             check=True
#         )

#         print("[DEBUG] FFmpeg decode successful. Output size:", len(result.stdout), "bytes")
#         return result.stdout

#     except subprocess.CalledProcessError as e:
#         print("[ERROR] FFmpeg failed to decode audio.")
#         print("[ERROR] Command used:", " ".join(e.cmd) if e.cmd else "N/A")
#         print("[ERROR] Return code:", e.returncode)
#         print("[ERROR] FFmpeg stderr output:")
#         print(e.stderr.decode("utf-8", errors="replace"))

#         raise RuntimeError("FFmpeg failed to decode audio") from e
# def diagnose_audio_file(audio_bytes: bytes):
#     """Diagnose the audio file without decoding"""
#     try:
#         result = subprocess.run(
#             [
#                 "ffmpeg",
#                 "-hide_banner",
#                 "-i", "pipe:0",
#                 "-f", "null",
#                 "-"
#             ],
#             input=audio_bytes,
#             stdout=subprocess.PIPE,
#             stderr=subprocess.PIPE,
#             timeout=10
#         )
        
#         stderr_output = result.stderr.decode('utf-8', errors='replace')
#         print(f"[DIAGNOSE] FFmpeg file analysis:")
#         print(stderr_output)
#         return stderr_output
        
#     except Exception as e:
#         print(f"[DIAGNOSE] Failed to analyze file: {e}")
#         return None
# def decode_audio_bytes_to_numpy(audio_bytes: bytes, sr: int = 16000) -> Tuple[np.ndarray, int]:
#     diagnose_audio_file(audio_bytes)

#     try:
#         print(f"[DEBUG] Starting FFmpeg decode to numpy array, target sr={sr}")
        
#         result = subprocess.run(
#             [
#                 "ffmpeg",
#                 "-hide_banner",
#                 "-loglevel", "warning",
#                 "-i", "pipe:0",
#                 "-ar", str(sr),
#                 "-ac", "1",
#                 "-f", "f32le",
#                 "-y",
#                 "pipe:1"
#             ],
#             input=audio_bytes,
#             stdout=subprocess.PIPE,
#             stderr=subprocess.PIPE,
#             check=True,
#             timeout=60
#         )

#         # Convert raw bytes to numpy array
#         audio_f32 = np.frombuffer(result.stdout, dtype=np.float32)
#         print(f"[DEBUG] Decoded {len(audio_f32)} samples at {sr}Hz")
        
#         return audio_f32, sr

#     except subprocess.CalledProcessError as e:
#         print(f"[ERROR] FFmpeg decode failed: {e.stderr.decode('utf-8', errors='replace')}")
#         raise RuntimeError("FFmpeg failed to decode audio") from e
# ----------------------------
# Language detection + ASR routing
# ----------------------------
def detect_language_quick_from_array(audio_f32: np.ndarray, sr: int, seconds: int = 12) -> Tuple[str, float]:
    n = min(int(seconds * sr), audio_f32.shape[0])
    det_model = get_det_model()
    segs, info = det_model.transcribe(
        audio_f32[:n],
        language=None,
        beam_size=1,
        temperature=0.0,
        vad_filter=True
    )
    return info.language, float(getattr(info, "language_probability", 0.0))

def transcribe_routed_from_array(audio_f32: np.ndarray, sr: int) -> Dict[str, Any]:
    lang, prob = detect_language_quick_from_array(audio_f32, sr)
    model_id = WHISPER_EN_MODEL if (lang == "en" and prob >= LANG_CONF_THR) else WHISPER_OTHER_MODEL

    asr = get_asr(model_id)
    segments, info = asr.transcribe(
        audio_f32,                         # NumPy float32 mono
        task="translate",
        language=None,
        vad_filter=True,
        beam_size=5,
        temperature=0.0,
        word_timestamps=True
    )
    seg_list = list(segments)

    words_json = []
    for s in seg_list:
        wlist = []
        if getattr(s, "words", None):
            for w in s.words:
                if w.start is None or w.end is None:
                    continue
                wlist.append({
                    "start": float(w.start),
                    "end": float(w.end),
                    "word": w.word,
                    "prob": float(getattr(w, "probability", 0.0)) if hasattr(w, "probability") else None
                })
        words_json.append({
            "start": float(s.start),
            "end": float(s.end),
            "text": s.text,
            "words": wlist
        })

    full_text = "".join(s["text"] for s in words_json)
    return {
        "model_used": model_id,
        "det_lang": lang,
        "det_prob": prob,
        "segments_json": words_json,
        "text": full_text
    }

# ----------------------------
# Word→speaker alignment
# ----------------------------
def _find_speaker_at(t: float, spk_segs: List[Tuple[float,float,str]], last_idx: int = 0) -> Tuple[str,int]:
    i = last_idx
    n = len(spk_segs)
    while i < n and spk_segs[i][1] < t:
        i += 1
    for j in (i-1, i):
        if 0 <= j < n:
            s, e, spk = spk_segs[j]
            if s <= t <= e:
                return spk, j
    j = min(max(i, 0), n-1) if n else 0
    return (spk_segs[j][2] if n else "S1"), j

def align_words_to_speakers(spk_segs: List[Tuple[float,float,str]], segments_json: List[Dict[str,Any]], max_gap: float = 0.6):
    if not spk_segs:
        return [{
            "start": s["start"],
            "end": s["end"],
            "speaker": "S1",
            "text": s["text"].strip(),
            "overlap": False
        } for s in segments_json]

    words = []
    last_idx = 0
    for seg in segments_json:
        wlist = seg.get("words") or []
        if not wlist:
            mid = (seg["start"] + seg["end"]) / 2.0
            spk, last_idx = _find_speaker_at(mid, spk_segs, last_idx)
            words.append({"start": seg["start"], "end": seg["end"], "word": seg["text"].strip(), "speaker": spk})
            continue
        for w in wlist:
            if w["start"] is None or w["end"] is None:
                continue
            mid = (w["start"] + w["end"]) / 2.0
            spk, last_idx = _find_speaker_at(mid, spk_segs, last_idx)
            words.append({"start": float(w["start"]), "end": float(w["end"]), "word": w["word"], "speaker": spk})

    turns = []
    cur = None
    for w in words:
        if cur is None or w["speaker"] != cur["speaker"] or (w["start"] - cur["end"]) > max_gap:
            if cur: turns.append(cur)
            cur = {"start": w["start"], "end": w["end"], "speaker": w["speaker"], "text": w["word"], "overlap": False}
        else:
            cur["end"] = w["end"]
            cur["text"] += (" " + w["word"])
    if cur: turns.append(cur)
    return turns

# ----------------------------
# Summarization + extraction (LLM)
# ----------------------------
BASIC_PROMPT = """Summarize the following multi-speaker transcript.

Rules:
- Speakers are labeled (e.g., S1, S2). If attribution is uncertain, say so.
- Be concise and factual. Do not invent details.
- Keep it under ~180 words unless crucial details require more.

Return:
1) Global summary: 5–8 bullets covering the main points.
2) Per-speaker notes: for each speaker (S1, S2…), 2–4 bullets on stance/requests/commitments.
3) Action items: owner → task → due date (if mentioned).
4) Open questions or decisions made.

Transcript:
"""

TODO_PROMPT = """You are extracting ACTION ITEMS from a multi-speaker transcript.

Return ONLY strict JSON in this schema (no extra text):

{
  "items": [
    {
      "owner": "S1 or name if explicit",
      "speaker_label": "S1/S2/... (who spoke the line that defines the action)",
      "task": "short imperative task",
      "due_at": "ISO 8601 timestamp with timezone or null",
      "start_time": number or null,
      "end_time": number or null,
      "confidence": number between 0 and 1
    }
  ]
}

Transcript:
"""

BLINDSPOT_PROMPT = """Detect conversational blindspots from the transcript.

Types include: tension, avoidance, commitment slippage, contradiction, negativity spikes, dominance imbalance, ambiguity on ownership or deadline.

Return ONLY strict JSON in this schema:

{
  "signals": [
    {
      "start_time": number,
      "end_time": number,
      "speaker_label": "S1/S2/...",
      "label": "one of the types or a short tag",
      "evidence": "brief textual evidence",
      "score": number between 0 and 1,
      "confidence": number between 0 and 1
    }
  ]
}

Transcript:
"""

def turns_to_text(turns: List[Dict[str,Any]]) -> str:
    lines = []
    for t in turns:
        start = t.get("start", 0.0)
        end = t.get("end", 0.0)
        spk = t.get("speaker", "S1")
        txt = (t.get("text") or "").strip().replace("\n", " ")
        ov = t.get("overlap", False)
        lines.append(f"[{start:.2f}-{end:.2f}] {spk}{' (overlap)' if ov else ''}: {txt}")
    return "\n".join(lines)

def summarize(turns: List[Dict[str,Any]]) -> str:
    if not client:
        return "(summary unavailable: OPENAI_API_KEY not set)"
    transcript = turns_to_text(turns)
    msg = BASIC_PROMPT + transcript
    resp = client.chat.completions.create(
        model=SUMMARY_MODEL,
        messages=[
            {"role": "system", "content": "You are a concise, accurate meeting summarizer."},
            {"role": "user", "content": msg},
        ],
    )
    return resp.choices[0].message.content

def _strip_json(s: str) -> str:
    # remove markdown fences if LLM adds them
    s = re.sub(r"^```(json)?", "", s.strip())
    s = re.sub(r"```$", "", s.strip())
    return s.strip()

def extract_todos(turns: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    if not client:
        return []
    transcript = turns_to_text(turns)
    resp = client.chat.completions.create(
        model=SUMMARY_MODEL,
        messages=[
            {"role": "system", "content": "Extract action items reliably and return strict JSON only."},
            {"role": "user", "content": TODO_PROMPT + transcript},
        ],
    )
    raw = _strip_json(resp.choices[0].message.content or "{}")
    try:
        data = json.loads(raw)
        items = data.get("items") or []
        out = []
        for i in items:
            out.append({
                "owner": i.get("owner"),
                "speaker_label": i.get("speaker_label"),
                "task": i.get("task"),
                "due_at": i.get("due_at"),
                "start_time": i.get("start_time"),
                "end_time": i.get("end_time"),
                "confidence": float(i.get("confidence") or 0.0)
            })
        return out
    except Exception:
        return []

def detect_blindspots(turns: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    if not client:
        return []
    transcript = turns_to_text(turns)
    resp = client.chat.completions.create(
        model=SUMMARY_MODEL,
        messages=[
            {"role": "system", "content": "Detect conversational blindspots and return strict JSON only."},
            {"role": "user", "content": BLINDSPOT_PROMPT + transcript},
        ],
    )
    raw = _strip_json(resp.choices[0].message.content or "{}")
    try:
        data = json.loads(raw)
        sigs = data.get("signals") or []
        out = []
        for s in sigs:
            out.append({
                "start_time": float(s.get("start_time") or 0.0),
                "end_time": float(s.get("end_time") or 0.0),
                "speaker_label": s.get("speaker_label"),
                "label": s.get("label"),
                "evidence": s.get("evidence"),
                "score": float(s.get("score") or 0.0),
                "confidence": float(s.get("confidence") or 0.0)
            })
        return out
    except Exception:
        return []

# ----------------------------
# S3 helpers
# ----------------------------
def s3_download_to_bytes(key: str) -> bytes:
    buf = io.BytesIO()
    s3.download_fileobj(S3_BUCKET, key, buf)
    return buf.getvalue()

# ----------------------------
# Worker core
# ----------------------------
def ensure_session(conn, session_id: uuid.UUID, user_id: uuid.UUID, s3_key: str, title: str):
    started_at = datetime.now(timezone.utc)
    conn.execute(SQL_UPSERT_SESSION_FROM_JOB, (session_id, user_id, title, started_at, s3_key))
    return session_id

def process_job(job: Dict[str, Any]):
    """
    Expected job payload:
    {
      "job_id": "...",            # optional
      "file_id": "...",           # optional
      "user_id": "...",           # required
      "s3_key": "users/...m4a",   # required
      "session_id": "...",        # optional (API may assign; otherwise worker creates)
      "title": "Session",         # optional
      "started_at": "...",        # optional ISO
      "content_type": "audio/m4a" # optional
    }
    """
    job_id = job.get("job_id")
    user_id = uuid.UUID(job["user_id"])
    session_id = uuid.UUID(job.get("session_id", str(uuid.uuid4())))
    s3_key = job["s3_key"]
    title = job.get("title", "Session")

    asr_run_id = uuid.uuid4()

    with psycopg.connect(DB_URL, autocommit=True) as conn:
        if job_id:
            try:
                conn.execute(
                    "INSERT INTO jobs (id, session_id, type, status, started_at) VALUES (%s, %s, 'transcription', 'running', now()) ON CONFLICT (id) DO UPDATE SET status='running'",
                    (uuid.UUID(job_id), session_id)
                )
            except Exception:
                pass

        ensure_session(conn, session_id, user_id, s3_key, title)

        params = {
            "detect_model": WHISPER_DETECT_MODEL,
            "en_model": WHISPER_EN_MODEL,
            "other_model": WHISPER_OTHER_MODEL,
            "device": DEVICE,
            "compute_type": COMPUTE_TYPE,
            "lang_conf_thr": LANG_CONF_THR,
            "diarization": bool(HUGGINGFACE_TOKEN and _HAS_PYANNOTE),
            "decode": "ffmpeg_in_memory_16k_mono_f32"
        }
        conn.execute(SQL_INSERT_ASR_RUN, (asr_run_id, session_id, json.dumps(params)))

    # 1) Download compressed audio bytes and decode once (in-memory) to PCM
    audio_bytes = s3_download_to_bytes(s3_key)
    print(f"Downloaded file size: {len(audio_bytes)} bytes")

    if not audio_bytes:
        raise ValueError("Downloaded audio is empty")
    
    # wav_bytes = decode_audio_bytes_to_wav(audio_bytes)

    # if not wav_bytes or len(wav_bytes) == 0:
    #     raise ValueError("Decoded audio is empty (no bytes returned)")

    # try:
    #     audio_f32, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    #     print(f"[DEBUG] Decoded waveform shape: {audio_f32.shape}, Sample rate: {sr}")
    # except Exception as e:
    #     print("[ERROR] soundfile could not read WAV bytes")
    #     raise
    audio_f32, sr = decode_m4a_to_pcm_f32(audio_bytes, target_sr=16000)
    print(f"[DEBUG] Decoded waveform: shape={audio_f32.shape}, sr={sr}")
    if audio_f32.size == 0:
        raise ValueError("Decoded audio is empty (no samples)")

    try:
        # 2) Diarize + Transcribe using the same PCM buffer
        spk_segs = diarize_waveform(audio_f32, sr)
        asr = transcribe_routed_from_array(audio_f32, sr)
        turns = align_words_to_speakers(spk_segs, asr["segments_json"])

        # 3) Persist transcript, segments
        word_count = len(asr["text"].split())

        with psycopg.connect(DB_URL, autocommit=True) as conn:
            tid = uuid.uuid4()
            conn.execute(SQL_INSERT_TRANSCRIPT, (tid, session_id, asr["text"], asr["det_lang"], word_count))
            for t in turns:
                seg_id = uuid.uuid4()
                conn.execute(
                    SQL_INSERT_SEGMENT,
                    (seg_id, session_id, float(t["start"]), float(t["end"]), t["speaker"], t["text"])
                )

            # 4) LLM summary (and save to summaries)
            summary_text = summarize(turns)
            conn.execute(
                SQL_INSERT_SUMMARY,
                (uuid.uuid4(), session_id, summary_text, SUMMARY_MODEL, asr["det_lang"], float(asr["det_prob"]))
            )

            # 5) To-dos (one action item per row)
            todos = extract_todos(turns)
            for idx, t in enumerate(todos):
                conn.execute(
                    SQL_INSERT_TODO,
                    (
                        uuid.uuid4(),
                        session_id,
                        t.get("owner"),
                        t.get("speaker_label"),
                        t.get("task"),
                        t.get("due_at"),            # ISO string or None; PG will cast
                        SUMMARY_MODEL,
                        asr["det_lang"],
                        float(t.get("confidence") or 0.0),
                        idx
                    )
                )
                if ENABLE_EVENTS and t.get("task"):
                    conn.execute(
                        SQL_INSERT_EVENT,
                        (
                            uuid.uuid4(), session_id, 'todo',
                            float(t.get("start_time") or 0.0),
                            float(t.get("end_time") or 0.0),
                            t.get("task"), None, None, None,
                            json.dumps({"owner": t.get("owner"), "speaker_label": t.get("speaker_label")})
                        )
                    )

            # 6) Blindspots
            blindspots = detect_blindspots(turns)
            for b in blindspots:
                conn.execute(
                    SQL_INSERT_BLINDSPOT,
                    (
                        uuid.uuid4(),
                        session_id,
                        float(b.get("start_time") or 0.0),
                        float(b.get("end_time") or 0.0),
                        b.get("speaker_label"),
                        b.get("label"),
                        b.get("evidence"),
                        float(b.get("score") or 0.0),
                        SUMMARY_MODEL,
                        asr["det_lang"],
                        float(b.get("confidence") or 0.0)
                    )
                )
                if ENABLE_EVENTS and b.get("label"):
                    conn.execute(
                        SQL_INSERT_EVENT,
                        (
                            uuid.uuid4(), session_id, 'blindspot',
                            float(b.get("start_time") or 0.0),
                            float(b.get("end_time") or 0.0),
                            b.get("label"),
                            b.get("evidence"),
                            float(b.get("score") or 0.0),
                            None,
                            json.dumps({"speaker_label": b.get("speaker_label")})
                        )
                    )

            # 7) Mark session ready, files/jobs/asr_run complete
            conn.execute(SQL_UPDATE_SESSION_READY, (session_id,))
            try:
                row = conn.execute(SQL_FIND_FILE_BY_S3, (s3_key,)).fetchone()
                if row and row[0]:
                    conn.execute(SQL_UPDATE_FILE_STATUS, (row[0],))
            except Exception:
                pass
            if job_id:
                try:
                    conn.execute("UPDATE jobs SET status='completed', finished_at=now() WHERE id=%s", (uuid.UUID(job_id),))
                except Exception:
                    pass
            conn.execute(SQL_COMPLETE_ASR_RUN, (asr_run_id,))

        print(f"[OK] session={session_id} user={user_id} key={s3_key} processed")

    except Exception as e:
        print("ERROR during processing:", e)
        with psycopg.connect(DB_URL, autocommit=True) as conn:
            try:
                conn.execute(SQL_FAIL_ASR_RUN, (asr_run_id,))
            except Exception:
                pass
            if job_id:
                try:
                    conn.execute("UPDATE jobs SET status='failed', finished_at=now() WHERE id=%s", (uuid.UUID(job_id),))
                except Exception:
                    pass
        raise

# ----------------------------
# Main loop
# ----------------------------
def main():
    print(f"Worker online. Queue: {INGEST_LIST}")
    while True:
        try:
            popped = r.brpop(INGEST_LIST, timeout=10)  # block up to 10s, then loop
            if not popped:
                continue
            _, payload = popped
            job = json.loads(payload)
            process_job(job)
        except KeyboardInterrupt:
            print("Shutting down…")
            break
        except Exception as e:
            print("ERROR:", e)
            time.sleep(1)

if __name__ == "__main__":
    main()
