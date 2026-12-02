"""Hindi audio self-test.  Run from the main folder:  python check_hindi.py"""

import os
from drowsy import alerts as A

print(
    "1. pygame mixer :",
    "OK" if A._MIXER else "NOT AVAILABLE -> " + (A._MIXER_ERR or "pip install pygame"),
)
print(
    "2. audio folder :",
    A.CLIP_DIR,
    "(exists)" if os.path.isdir(A.CLIP_DIR) else "(MISSING)",
)
miss = A.clips_missing()
print(
    "3. Hindi clips  :",
    (
        "all %d present" % len(A.hindi_texts())
        if not miss
        else "%d of %d missing -> run: python gen_hindi_audio.py"
        % (len(miss), len(A.hindi_texts()))
    ),
)
print("4. Windows Hindi voice installed:", A.has_hindi_voice())
if A._MIXER and not miss:
    print("5. Playing one Hindi clip now...")
    p = A.speak(A.LINES["hi"]["fatigue"], "hi")
    if p:
        p.wait()
    print("   Nothing heard? Check the volume and the output device.")
else:
    print("5. Skipped playback (fix 1-3 first).")
