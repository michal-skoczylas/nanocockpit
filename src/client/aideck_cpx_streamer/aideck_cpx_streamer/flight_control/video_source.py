"""Obsługa źródeł wideo (AI-Deck Wi-Fi, kamerka, plik) oraz opcjonalnego zapisu MP4."""

from __future__ import annotations

import signal
import time
from typing import Any, Callable, Iterator, Optional

import cv2

from .config import ControllerConfig


class VideoSource:
    """Dostarcza strumień klatek BGR (+ opcjonalnie ToF) i zarządza nagrywaniem."""

    def __init__(self, config: ControllerConfig, on_sigint: Optional[Callable] = None) -> None:
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._client: Any = None
        self._writer: Optional[cv2.VideoWriter] = None
        self.label = "AI-Deck Wi-Fi"

        if config.video_path is not None:
            self._cap = cv2.VideoCapture(str(config.video_path))
            if not self._cap.isOpened():
                raise RuntimeError(f"Nie można otworzyć pliku wideo: {config.video_path}")
            self.label = f"Plik wideo ({config.video_path.name})"
        elif config.webcam:
            print("📷 [Kamera] Uruchamianie lokalnej kamerki...")
            self._cap = cv2.VideoCapture(0)
            if not self._cap.isOpened():
                raise RuntimeError("Nie można otworzyć lokalnej kamerki.")
            self.label = "Lokalna kamerka"
        else:
            from aideck_cpx_streamer.cpx import StreamerClient

            self._client = StreamerClient(
                host=config.video.aideck_host,
                port=config.video.aideck_port,
                udp_send=True,
            )
            if on_sigint is not None:
                signal.signal(signal.SIGINT, on_sigint)
            self.label = f"AI-Deck Wi-Fi ({config.video.aideck_host}:{config.video.aideck_port})"

        if config.record_path is not None:
            config.record_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"🎥 [Nagrywanie] Zapis surowego wideo do: {config.record_path}")

    def frames(self, is_stopped_fn: Callable[[], bool]) -> Iterator[tuple[Any, Any, Any]]:
        if self._cap is not None:
            while not is_stopped_fn():
                ret, frame = self._cap.read()
                if not ret:
                    if self.config.video_path is not None:
                        print("🎬 [Wideo] Koniec pliku wideo.")
                        break
                    time.sleep(0.03)
                    continue
                yield frame, None, None
        elif self._client is not None:
            for frame, tof, meta in self._client.receive():
                if is_stopped_fn():
                    break
                yield frame, tof, meta

    def ack_frame(self, meta: Any) -> None:
        if self._client is not None and meta is not None:
            self._client.send_reply(meta, None)

    def write_record_frame(self, vis_bgr: Any) -> None:
        if self.config.record_path is None:
            return
        h, w = vis_bgr.shape[:2]
        if self._writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            rec_fps = 15.0 if (self.config.webcam or self.config.video_path is not None) else 10.0
            self._writer = cv2.VideoWriter(str(self.config.record_path), fourcc, rec_fps, (w, h))
        self._writer.write(vis_bgr)

    def shutdown_client(self) -> None:
        if self._client is not None:
            try:
                self._client.shutdown()
            except Exception:
                pass

    def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None
        if self._client is not None:
            self.shutdown_client()
            self._client = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
