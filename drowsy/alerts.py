"""Sound alerts: Windows beeps + built-in speech, English and/or Hindi.
Hindi plays from pre-generated mp3 clips (audio/ folder) when available, else falls back to a Windows Hindi voice.
"""

import os, time, base64, hashlib, threading, subprocess

try:
    import winsound
except (
    ImportError
):  # non-Windows: silent stubs so the logic can still be imported / tested
    winsound = None
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

LINES = {
    "en": dict(
        drowsy=[
            "Wake up! Wake up!",
            "Danger! You are falling asleep. Wake up now!",
            "Wake up! Wake up!",
            "Drowsiness detected. Please pull over.",
        ],
        fatigue="You seem tired. Stay alert.",
        distraction="Eyes on the road!",
        break_="You have been tired for a while. Take a break at the next safe stop.",
    ),
    "hi": dict(
        drowsy=[
            "जागो! जागो!",
            "खतरा! आपको नींद आ रही है। तुरंत जागिए!",
            "जागो! जागो!",
            "कृपया गाड़ी किनारे रोकिए।",
        ],
        fatigue="आप थके हुए लग रहे हैं। सतर्क रहिए।",
        distraction="सड़क पर ध्यान दीजिए!",
        break_="आप काफ़ी देर से थके हुए हैं। अगले सुरक्षित स्थान पर रुककर आराम कीजिए।",
    ),
}

CLIP_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audio"
)
_MIXER_ERR = None
try:
    import pygame

    pygame.mixer.init()
    _MIXER = True
except Exception as e:
    _MIXER, _MIXER_ERR = False, repr(e)
_warned = set()


def clip_path(text):
    return os.path.join(
        CLIP_DIR, hashlib.md5(text.encode("utf-8")).hexdigest() + ".mp3"
    )


def hindi_texts():
    h = LINES["hi"]
    return list(
        dict.fromkeys(
            h["drowsy"] + [h[k] for k in ("fatigue", "distraction", "break_")]
        )
    )  # unique lines


def clips_missing():
    return [t for t in hindi_texts() if not os.path.exists(clip_path(t))]


def clips_available():
    return _MIXER and not clips_missing()


class _Clip:
    """Plays an mp3 through pygame's music stream (most reliable for mp3). Looks like a subprocess
    (poll / terminate / wait) so the existing alarm loop works unchanged."""

    def __init__(self, path, volume=1.0):
        pygame.mixer.music.load(path)
        pygame.mixer.music.set_volume(min(max(volume, 0), 1))
        pygame.mixer.music.play()

    def poll(self):
        return None if pygame.mixer.music.get_busy() else 0

    def terminate(self):
        pygame.mixer.music.stop()

    def wait(self):
        while self.poll() is None:
            time.sleep(0.05)


def _beep(freq, ms):
    if winsound:
        winsound.Beep(freq, ms)
    else:
        time.sleep(ms / 1000)


def speak(text, lang="en", rate=1, volume=100):
    """Hindi: local mp3 clip if present. Otherwise Windows speech via PowerShell
    (-EncodedCommand so Hindi / quotes survive). Returns a process-like object (or None).
    """
    if lang == "hi" and _MIXER and os.path.exists(clip_path(text)):
        try:
            return _Clip(clip_path(text), volume / 100.0)
        except Exception as e:
            if "clip" not in _warned:
                _warned.add("clip")
                print(
                    "Hindi clip could not be played:", e, "-> trying the Windows voice"
                )
    if os.name != "nt":
        return None
    voice = (
        (
            "$s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::NotSet,[System.Speech.Synthesis.VoiceAge]::NotSet,0,"
            "[System.Globalization.CultureInfo]::GetCultureInfo('hi-IN'));"
        )
        if lang == "hi"
        else ""
    )
    ps = (
        "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"{voice} $s.Volume = {volume}; $s.Rate = {rate}; $s.Speak('{text.replace(chr(39), chr(39)*2)}')"
    )
    enc = base64.b64encode(ps.encode("utf-16-le")).decode()
    return subprocess.Popen(
        ["powershell", "-NoProfile", "-EncodedCommand", enc], creationflags=NO_WINDOW
    )


def has_hindi_voice():
    if os.name != "nt":
        return False
    ps = (
        "Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer)"
        ".GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Culture.Name }"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=NO_WINDOW,
        ).stdout
        return any(l.strip().lower().startswith("hi") for l in out.splitlines())
    except Exception:
        return False


class AudioManager:
    """alarm: continuous siren + spoken warning while set. play(kind): one-shot cue. Alarm always has priority."""

    def __init__(self, lang="en"):
        self.muted, self.alarm, self._lock = False, threading.Event(), threading.Lock()
        self.langs = ["en"]
        if lang in ("hi", "both"):
            if clips_available():
                self.langs = ["hi"] if lang == "hi" else ["en", "hi"]
                print("Hindi audio: using local clips in", CLIP_DIR)
            elif has_hindi_voice():
                self.langs = ["hi"] if lang == "hi" else ["en", "hi"]
                print("Hindi audio: using the Windows Hindi voice")
            else:
                why = []
                if not _MIXER:
                    why.append(
                        "pygame mixer unavailable (%s)"
                        % (_MIXER_ERR or "run: pip install pygame")
                    )
                elif clips_missing():
                    why.append(
                        "%d of %d clips missing in %s (run: python gen_hindi_audio.py)"
                        % (len(clips_missing()), len(hindi_texts()), CLIP_DIR)
                    )
                print("Hindi audio NOT available -> using English.", "; ".join(why))
        threading.Thread(target=self._alarm_loop, daemon=True).start()

    def _alarm_loop(self):
        i = 0
        while True:
            if self.alarm.is_set() and not self.muted:
                for _ in range(3):
                    if not self.alarm.is_set():
                        break
                    _beep(1500, 120)
                    _beep(2300, 120)
                if self.alarm.is_set() and not self.muted:
                    lg = self.langs[i % len(self.langs)]
                    line = LINES[lg]["drowsy"][(i // len(self.langs)) % 4]
                    i += 1
                    p = speak(line, lg)
                    while (
                        p is not None and p.poll() is None
                    ):  # stop talking the moment the alarm is cleared
                        if not self.alarm.is_set() or self.muted:
                            p.terminate()
                            break
                        time.sleep(0.05)
            else:
                i = 0
                time.sleep(0.05)

    def play(self, kind):
        threading.Thread(target=self._oneshot, args=(kind,), daemon=True).start()

    def _oneshot(self, kind):
        if self.muted or self.alarm.is_set() or not self._lock.acquire(blocking=False):
            return
        try:
            cue = {
                "fatigue": ("fatigue", [(1200, 200), (1200, 200)], 85),
                "distraction": ("distraction", [(1800, 100), (1800, 100)], 100),
                "break": ("break_", [(1000, 300)], 90),
            }[kind]
            for f, d in cue[1]:
                _beep(f, d)
                time.sleep(0.1)
            for lg in self.langs:
                if self.muted or self.alarm.is_set():
                    break
                p = speak(LINES[lg][cue[0]], lg, rate=0, volume=cue[2])
                if p:
                    p.wait()
        finally:
            self._lock.release()
