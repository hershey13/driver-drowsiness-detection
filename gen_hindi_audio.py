"""Run once (needs internet): python gen_hindi_audio.py  -> creates audio/*.mp3 for every Hindi line."""

import os, asyncio, edge_tts
from drowsy.alerts import CLIP_DIR, clip_path, hindi_texts

VOICE = "hi-IN-SwaraNeural"  # female; use "hi-IN-MadhurNeural" for male


async def main():
    os.makedirs(CLIP_DIR, exist_ok=True)
    for t in hindi_texts():
        await edge_tts.Communicate(t, VOICE).save(clip_path(t))
        print("saved", t)


asyncio.run(main())
print("Done. Now run: python check_hindi.py")
