import cv2
import os
import hashlib
import numpy as np
import threading
import time
import logging

# 抑制 FFmpeg HEVC 解码日志刷屏
os.environ["OPENCV_LOG_LEVEL"] = "FATAL"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"

# 全局共享帧，供 Web 视频流读取
shared_frame = None
_shared_lock = threading.Lock()


class XiaomiStream:
    """小米摄像头RTSP流处理器"""

    def __init__(self, rtsp_url, width=1280, height=720):
        self.rtsp_url = rtsp_url
        self.width = width
        self.height = height
        self.frame = None
        self._frame_consumed = True  # 防止帧积压
        self._frame_lock = threading.Lock()
        self._last_frame_hash = None   # 帧变化检测
        self._stale_count = 0          # 连续旧帧计数
        self.running = False
        self.capture_thread = None
        self.logger = logging.getLogger(__name__)

        self.cap = cv2.VideoCapture()
        self._configure_capture()

    def _configure_capture(self):
        """配置视频捕获参数"""
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FPS, 15)

        if hasattr(cv2, 'CAP_FFMPEG'):
            self.cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)

    def start(self):
        """启动视频流捕获"""
        if not self.running:
            self.running = True
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
            self.logger.info("小米摄像头视频流已启动")

    def _ensure_shared_frame(self):
        """确保全局 shared_frame 非空，重连期间发送占位帧"""
        global shared_frame
        with _shared_lock:
            if shared_frame is None:
                shared_frame = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(shared_frame, "Connecting...", (180, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (128, 128, 128), 2)

    def stop(self):
        """停止视频流捕获"""
        self.running = False
        if self.capture_thread:
            self.capture_thread.join()
        if self.cap.isOpened():
            self.cap.release()
        self.logger.info("小米摄像头视频流已停止")

    def _capture_loop(self):
        """视频捕获循环"""
        reconnect_delay = 1  # 初始退避 1 秒
        self._ensure_shared_frame()  # 初始占位帧
        while self.running:
            try:
                if not self.cap.isOpened():
                    self.cap.open(self.rtsp_url)
                    if not self.cap.isOpened():
                        time.sleep(reconnect_delay)
                        reconnect_delay = min(reconnect_delay * 2, 30)
                        continue
                    reconnect_delay = 1  # 打开成功，重置退避
                    self.logger.info("RTSP 连接成功")
                    continue

                ret, frame = self.cap.read()
                if ret:
                    # 帧变化检测：连续读到相同画面判定流冻结
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    h, w = gray.shape
                    roi = np.concatenate([gray[0, :], gray[h // 2, :], gray[-1, :]])
                    frame_hash = hashlib.md5(roi.tobytes()).hexdigest()

                    if frame_hash == self._last_frame_hash:
                        self._stale_count += 1
                        # HEVC 流 I 帧间隔大，阈值放宽到 60 帧（约 4-10 秒）
                        if self._stale_count > 60:
                            self.logger.warning(f"检测到流冻结（{self._stale_count}帧未变化），触发重连")
                            self.cap.release()
                            self._last_frame_hash = None
                            self._stale_count = 0
                            reconnect_delay = 5
                            self._ensure_shared_frame()
                            continue
                    else:
                        self._stale_count = 0
                        self._last_frame_hash = frame_hash

                    global shared_frame
                    frame = cv2.resize(frame, (self.width, self.height))
                    # 只有上一帧被消费后才更新，防止帧积压
                    with self._frame_lock:
                        if self._frame_consumed:
                            self.frame = frame
                            self._frame_consumed = False
                    # 生成一份缩略版供 Web 视频流使用（节省带宽）
                    with _shared_lock:
                        shared_frame = cv2.resize(frame, (640, 360))
                    reconnect_delay = 1  # 连接恢复后重置退避
                else:
                    time.sleep(0.1)

            except Exception as e:
                self.logger.error(f"视频捕获出错：{str(e)}")
                time.sleep(1)

    def get_frame(self):
        """获取最新帧（带消费标记，防止积压）"""
        with self._frame_lock:
            if self.frame is None:
                return None
            frame = self.frame.copy()
            self._frame_consumed = True
            return frame

    def is_connected(self):
        """检查是否连接"""
        return self.cap.isOpened() and self.running

    def get_shared_frame(self):
        """获取共享缩略帧（供 Web 视频流使用）"""
        with _shared_lock:
            return shared_frame.copy() if shared_frame is not None else None
