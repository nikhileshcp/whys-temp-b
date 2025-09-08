import os, tempfile, subprocess, numpy as np

def _run(cmd, stdin_bytes=None):
    """Helper to run ffmpeg and capture stdout/stderr"""
    p = subprocess.run(cmd, input=stdin_bytes,
                       stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    return p.returncode, p.stdout, p.stderr

def decode_m4a_to_pcm_f32(audio_bytes: bytes, target_sr: int = 16000):
    """
    Decode M4A (AAC/ALAC in MP4 container) to float32 PCM.
    Returns (audio_f32: np.ndarray [T], sr: int).
    Strategy:
      1) Direct decode from temp file
      2) If fails, remux to new M4A and decode
    """
    print(f"[DECODE] bytes in: {len(audio_bytes)}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".m4a") as tf:
        tf.write(audio_bytes)
        tf.flush()
        src_path = tf.name

    remux_path = None
    try:
        # Attempt A: direct decode
        print("[DECODE] Attempt A: direct file decode")
        cmdA = [
            "ffmpeg", "-hide_banner", "-loglevel", "warning",
            "-probesize", "64M", "-analyzeduration", "64M",
            "-fflags", "+genpts+discardcorrupt",
            "-err_detect", "ignore_err",
            "-i", src_path,
            "-vn", "-sn",
            "-ac", "1", "-ar", str(target_sr),
            "-f", "f32le", "pipe:1",
        ]
        rc, out, err = _run(cmdA)
        if rc == 0 and len(out) > 100:
            audio = np.frombuffer(out, dtype=np.float32)
            if audio.size > 0:
                print(f"[DECODE] Success A: {audio.size} samples @ {target_sr}Hz")
                return audio, target_sr
        if err:
            print("[DECODE][A][stderr]\n" + err.decode(errors="replace"))

        # Attempt B: remux
        print("[DECODE] Attempt B: remux to healthy M4A and decode")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".m4a") as rf:
            remux_path = rf.name
        cmdR = [
            "ffmpeg", "-hide_banner", "-loglevel", "warning",
            "-i", src_path,
            "-c", "copy", "-movflags", "+faststart",
            remux_path
        ]
        rcR, _, errR = _run(cmdR)
        if rcR != 0:
            if errR:
                print("[DECODE][Remux][stderr]\n" + errR.decode(errors="replace"))
            raise RuntimeError("Remux failed")

        # Decode remuxed
        cmdB = [
            "ffmpeg", "-hide_banner", "-loglevel", "warning",
            "-probesize", "64M", "-analyzeduration", "64M",
            "-fflags", "+genpts+discardcorrupt",
            "-err_detect", "ignore_err",
            "-i", remux_path,
            "-vn", "-sn",
            "-ac", "1", "-ar", str(target_sr),
            "-f", "f32le", "pipe:1",
        ]
        rcB, outB, errB = _run(cmdB)
        if rcB == 0 and len(outB) > 100:
            audio = np.frombuffer(outB, dtype=np.float32)
            if audio.size > 0:
                print(f"[DECODE] Success B: {audio.size} samples @ {target_sr}Hz")
                return audio, target_sr
        if errB:
            print("[DECODE][B][stderr]\n" + errB.decode(errors="replace"))

        raise RuntimeError("FFmpeg decode produced no samples")

    finally:
        try: os.remove(src_path)
        except: pass
        if remux_path:
            try: os.remove(remux_path)
            except: pass
