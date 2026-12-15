"""Live demo: sign at the webcam, confirm, hear it.

    python -m glatrix.live --model models/glatrix.pt

Keys:  y = accept and speak     n = reject     1/2/3 = pick an alternative
       r = new conversation (resets context)   q = quit
Nothing is spoken until you accept (use --auto to speak confident guesses).
Hands down (out of frame / in lap) = end of a sign.
"""
from __future__ import annotations
import argparse
import queue
import shutil
import subprocess
import sys
import threading
from .context import ConversationContext, base_label
from .recognizer import Recognizer, Segmenter


class Speaker:
    """Speaks text without freezing the camera loop.

    Order of preference: macOS built-in `say` (reliable, offline), then pyttsx3,
    then printing. Speech runs on a background thread; a new phrase waits for
    the previous one to finish so words never overlap.
    """

    def __init__(self):
        self._q: queue.Queue[str] = queue.Queue()
        self._say_cmd = shutil.which("say") if sys.platform == "darwin" else None
        self.engine = None
        ready = threading.Event()
        threading.Thread(target=self._worker, args=(ready,), daemon=True).start()
        ready.wait(timeout=5)
        if not (self._say_cmd or self.engine):
            print("(no text-to-speech available: will print instead of speaking)")

    @staticmethod
    def clean(text: str) -> str:
        return base_label(text).replace("_", " ")

    def say(self, text: str):
        text = self.clean(text)
        print("SPEAK:", text)
        if self._say_cmd or self.engine:
            self._q.put(text)

    def _worker(self, ready: threading.Event):
        # pyttsx3 must be created on the thread that uses it
        if self._say_cmd is None:
            try:
                import pyttsx3
                self.engine = pyttsx3.init()
            except Exception:
                self.engine = None
        ready.set()
        while True:
            text = self._q.get()
            try:
                if self._say_cmd:
                    subprocess.run([self._say_cmd, text], check=False)
                elif self.engine:
                    self.engine.say(text); self.engine.runAndWait()
            except Exception as e:  # never let speech crash the demo
                print("(speech failed:", e, ")")


def main():
    import cv2
    from .tracker import Tracker, draw, open_camera
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/glatrix.pt")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--auto", action="store_true", help="speak confident guesses without confirming")
    a = ap.parse_args()

    rec, seg, ctx, spk = Recognizer(a.model), Segmenter(), ConversationContext(), Speaker()
    if not rec.valid_split:
        print("WARNING: this model was never tested on unseen signers. Accuracy is unknown.")
    cap, tr = open_camera(a.camera), Tracker()
    pending, history = None, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        feats, raw = tr.process(frame)
        segment = seg.push(feats)
        if segment is not None:
            pending = rec.decide(segment, ctx)
            if pending.status == "confident" and a.auto:
                ctx.accept(pending.sign); spk.say(pending.sign); history.append(pending.sign); pending = None

        view = cv2.flip(draw(frame, raw), 1)
        y = 28
        def put(t, c=(255, 255, 255)):
            nonlocal y
            cv2.putText(view, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2); y += 28
        put(f"phase: {ctx.phase()}   {'SIGNING' if seg.active else 'waiting'}")
        if pending:
            col = (0, 255, 0) if pending.status == "confident" else (0, 200, 255)
            put(f"{pending.status}: {pending.sign} ({pending.prob:.0%})  y=accept n=reject", col)
            put("  ".join(f"{i+1}:{s} {p:.0%}" for i, (s, p) in enumerate(pending.alternatives)), col)
        put("said: " + " ".join(history[-6:]).replace("_", " "))
        cv2.imshow("glatrix live", view)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("r"):
            ctx.reset(); history.clear(); pending = None
        elif pending and k in (ord("y"), ord("1"), ord("2"), ord("3")):
            choice = pending.sign if k == ord("y") else pending.alternatives[int(chr(k)) - 1][0]
            ctx.accept(choice); spk.say(choice); history.append(choice); pending = None
        elif pending and k == ord("n"):
            pending = None


if __name__ == "__main__":
    main()
