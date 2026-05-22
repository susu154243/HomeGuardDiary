#!/usr/bin/env python3
"""
笔记本相机 MJPEG 推流服务
在 Windows 上运行，通过 HTTP 提供 MJPEG 视频流
WSL2 通过 HTTP 读取帧
"""
import cv2
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
import threading
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("webcam_pusher")

# 全局最新帧
latest_frame = None
frame_lock = threading.Lock()
camera_index = 0  # 0 = 默认相机


def camera_thread():
    """后台线程：持续从相机读取帧"""
    global latest_frame
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        # 尝试其他后端
        for backend in [cv2.CAP_MSMF, cv2.CAP_ANY]:
            logger.info(f"尝试后端 {backend}...")
            cap = cv2.VideoCapture(camera_index, backend)
            if cap.isOpened():
                break

    if not cap.isOpened():
        logger.error("无法打开任何相机设备")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)
    logger.info(f"相机已打开 (index={camera_index})")

    while True:
        ret, frame = cap.read()
        if ret:
            with frame_lock:
                latest_frame = frame.copy()
        time.sleep(0.05)  # ~20 FPS 采集


class MJPEGHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/mjpeg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            while True:
                with frame_lock:
                    frame = latest_frame
                if frame is not None:
                    _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                    self.wfile.write(jpeg.tobytes() + b"\r\n")
                time.sleep(0.1)
        elif self.path == "/frame":
            # 返回单帧 JPEG
            with frame_lock:
                frame = latest_frame
            if frame is not None:
                _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.end_headers()
                self.wfile.write(jpeg.tobytes())
            else:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"no frame")
        elif self.path == "/status":
            with frame_lock:
                has_frame = latest_frame is not None
                shape = latest_frame.shape if latest_frame is not None else None
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": has_frame, "shape": shape}).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass  # 静音日志


def main():
    port = 8558
    logger.info(f"Webcam MJPEG 服务启动于 http://0.0.0.0:{port}")
    logger.info(f"  MJPEG 流: http://localhost:{port}/mjpeg")
    logger.info(f"  单帧:     http://localhost:{port}/frame")
    logger.info(f"  状态:     http://localhost:{port}/status")

    t = threading.Thread(target=camera_thread, daemon=True)
    t.start()

    server = HTTPServer(("0.0.0.0", port), MJPEGHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("服务关闭")


if __name__ == "__main__":
    main()
