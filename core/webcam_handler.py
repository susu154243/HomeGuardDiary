"""笔记本相机视频流处理器"""
import cv2
import os
import hashlib
import numpy as np
import threading
import time
import logging

# 抑制 FFmpeg 日志
os.environ["OPENCV_LOG_LEVEL"] = "FATAL"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"


class WebcamStream:
    """笔记本相机流（通过 go2rtc RTSP 中转）"""

    def __init__(self, rtsp_url, width=1280, height=720):
        self.rtsp_url = rtsp_url
        self.width = width
        self.height = height
        self.frame = None
        self._frame_consumed = True
        self._frame_lock = threading.Lock()
        self.running = False
        self.capture_thread = None
        self.logger = logging.getLogger(__name__)

        self.cap = cv2.VideoCapture()
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FPS, 15)

    def start(self):
        if not self.running:
            self.running = True
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
            self.logger.info("笔记本相机视频流已启动")

    def stop(self):
        self.running = False
        if self.capture_thread:
            self.capture_thread.join()
        if self.cap.isOpened():
            self.cap.release()
        self.logger.info("笔记本相机视频流已停止")

    def _capture_loop(self):
        reconnect_delay = 1
        while self.running:
            try:
                if not self.cap.isOpened():
                    self.cap.open(self.rtsp_url)
                    time.sleep(reconnect_delay)
                    reconnect_delay = min(reconnect_delay * 2, 30)
                    continue

                ret, frame = self.cap.read()
                if ret:
                    frame = cv2.resize(frame, (self.width, self.height))
                    with self._frame_lock:
                        if self._frame_consumed:
                            self.frame = frame
                            self._frame_consumed = False
                    reconnect_delay = 1
                else:
                    time.sleep(0.1)

            except Exception as e:
                self.logger.error(f"笔记本相机捕获出错：{str(e)}")
                time.sleep(1)

    def get_frame(self):
        with self._frame_lock:
            if self.frame is None:
                return None
            frame = self.frame.copy()
            self._frame_consumed = True
            return frame

    def is_connected(self):
        return self.cap.isOpened() and self.running
