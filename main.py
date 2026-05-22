import time
import json
import logging
import yaml
import os
import threading
from datetime import datetime
from core.stream_handler import XiaomiStream
from core.webcam_handler import WebcamStream
from core.vision_processor import VisionAnalyzer
from core.gpu_guardian import VRAMProtector
from core.diary_engine import DiaryGenerator
from core.face_recognizer import FaceRecognizer
from core.event_detector import EventDetector
import web_server


class HomeGuardController:
    """主控制器"""

    def __init__(self):
        self._setup_logging()
        self.logger = logging.getLogger(__name__)

        self.config = self._load_config()

        gpu_cfg = self._load_json('config/gpu_limits.json')
        self.vram_protector = VRAMProtector(max_usage_gb=gpu_cfg.get('max_vram_usage_gb', 7.0))
        self.xiaomi_stream = XiaomiStream(self.config['camera_url'])

        # 笔记本相机（电视区+入户门区）
        webcam_url = self.config.get('webcam_url', '')
        if webcam_url:
            self.webcam_stream = WebcamStream(webcam_url)
        else:
            self.webcam_stream = None

        model_path = self.config['model']['yolov8_path']
        zones = gpu_cfg.get('zones', [])
        self.vision_analyzer = VisionAnalyzer(
            model_path=model_path,
            target_classes=gpu_cfg['detection_classes'],
            class_names=dict(zip(gpu_cfg['detection_classes'],
                                 gpu_cfg['detection_class_names'])),
            confidence=gpu_cfg['yolo_confidence_threshold'],
            interval=gpu_cfg['inference_interval_seconds'],
            zones=zones
        )

        # 笔记本相机独立检测器（无区域划分，仅事件检测）
        if self.webcam_stream:
            self.webcam_analyzer = VisionAnalyzer(
                model_path=model_path,
                target_classes=gpu_cfg['detection_classes'],
                class_names=dict(zip(gpu_cfg['detection_classes'],
                                     gpu_cfg['detection_class_names'])),
                confidence=gpu_cfg['yolo_confidence_threshold'],
                interval=gpu_cfg['inference_interval_seconds'],
                zones=[]
            )
            self.webcam_detector = EventDetector(config_path='data/events_config.json')
            self._webcam_last_face_check = 0
        llm_cfg = self.config['llm_api']
        self.diary_generator = DiaryGenerator(
            base_url=llm_cfg['base_url'],
            model_name=llm_cfg['model_name'],
            max_tokens=llm_cfg['max_tokens'],
            temperature=llm_cfg['temperature'],
            top_p=llm_cfg['top_p']
        )

        self.face_recognizer = FaceRecognizer()
        self.event_detector = EventDetector()
        self._last_person_name = ""
        self.daily_events = []
        self.last_report_time = time.time()
        self.last_face_check = 0
        self.last_cleanup_time = 0
        self._manual_trigger = threading.Event()
        self._running = True

    def _load_config(self):
        """加载主配置文件"""
        with open('config/config.yaml', 'r') as f:
            return yaml.safe_load(f)

    def _load_json(self, path):
        """加载 JSON 配置文件"""
        with open(path, 'r') as f:
            return json.load(f)

    def _setup_logging(self):
        """设置日志"""
        log_dir = 'data/logs'
        os.makedirs(log_dir, exist_ok=True)

        log_file = f"{log_dir}/{datetime.now().strftime('%Y%m%d')}.log"

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )

    def _keyboard_listener(self):
        """键盘监听线程：按 Enter 手动触发生成日记，后台运行兼容"""
        import sys
        trigger_file = os.path.join(os.path.dirname(__file__), '.trigger_diary')
        while self._running:
            try:
                if sys.stdin.isatty():
                    sys.stdin.readline()
                    self._manual_trigger.set()
                elif os.path.exists(trigger_file):
                    os.remove(trigger_file)
                    self._manual_trigger.set()
                time.sleep(0.5)
            except (EOFError, OSError):
                time.sleep(0.5)

    def _check_daily_report(self):
        """检查是否需要生成日报（自动或手动）"""
        current_hour = datetime.now().hour
        current_minute = datetime.now().minute
        sched = self.config.get('scheduling', {})
        report_hour = sched.get('daily_report_hour', 23)
        report_minute = sched.get('daily_report_minute', 50)

        # 触发窗口：目标分钟 ±10 分钟内，且距上次生成超过 30 分钟
        in_window = (current_hour == report_hour and abs(current_minute - report_minute) <= 10
                     and time.time() - self.last_report_time > 1800)
        auto_trigger = in_window
        manual_trigger = self._manual_trigger.is_set()

        if auto_trigger or manual_trigger:
            if manual_trigger:
                self.logger.info("收到手动触发，正在生成日记…")
                self._manual_trigger.clear()
            self._generate_daily_report()
            self.last_report_time = time.time()

    def _collect_today_events(self):
        """从文件系统收集今日所有截图事件"""
        events = []
        today_str = datetime.now().strftime("%Y%m%d")
        frames_dir = self.config['directories']['raw_frames']
        if not os.path.exists(frames_dir):
            return events

        for fname in os.listdir(frames_dir):
            if not fname.endswith(('.jpg', '.jpeg', '.png')):
                continue
            fpath = os.path.join(frames_dir, fname)
            try:
                base = fname.rsplit('.', 1)[0]
                parts = base.split('_')
                if len(parts) < 3 or parts[0] != 'event':
                    continue
                cls_id = int(parts[1])
                ts = int(parts[2])
                if time.strftime("%Y%m%d", time.localtime(ts)) != today_str:
                    continue
                events.append({
                    'timestamp': ts,
                    'class_id': cls_id,
                    'class_name': self.vision_analyzer.get_class_name(cls_id),
                    'confidence': 0,
                    'img_path': fpath,
                    'bbox': [],
                    'description': ''
                })
            except (ValueError, IndexError):
                continue
        # 去重：同一类别 ±2 秒内的事件视为重复，取时间戳最早的
        events.sort(key=lambda x: x['timestamp'])
        unique = []
        for e in events:
            duplicate = False
            for prev in unique:
                if prev['class_id'] == e['class_id'] and abs(prev['timestamp'] - e['timestamp']) <= 2:
                    duplicate = True
                    break
            if not duplicate:
                unique.append(e)
        return unique

    def _cleanup_old_screenshots(self, max_days=7):
        """清理超过 max_days 天的截图文件"""
        frames_dir = self.config['directories']['raw_frames']
        if not os.path.exists(frames_dir):
            return
        cutoff = time.time() - max_days * 86400
        count = 0
        for fname in os.listdir(frames_dir):
            if not fname.endswith(('.jpg', '.jpeg', '.png')):
                continue
            fpath = os.path.join(frames_dir, fname)
            ts = None
            try:
                base = fname.rsplit('.', 1)[0]
                parts = base.split('_')
                if len(parts) >= 3 and parts[0] == 'event':
                    ts = int(parts[2])
            except (ValueError, IndexError):
                pass
            if ts is None:
                ts = os.path.getmtime(fpath)
            if ts < cutoff:
                os.remove(fpath)
                count += 1
        if count > 0:
            self.logger.info(f"清理过期截图: 删除 {count} 个文件")

    def _cleanup_excess_screenshots(self, max_keep=300):
        """当截图数量超过阈值时，按时间戳从旧到新删除，保留最近的 max_keep 张"""
        frames_dir = self.config['directories']['raw_frames']
        if not os.path.exists(frames_dir):
            return
        files = []
        for fname in os.listdir(frames_dir):
            if not fname.endswith(('.jpg', '.jpeg', '.png')):
                continue
            fpath = os.path.join(frames_dir, fname)
            ts = None
            try:
                base = fname.rsplit('.', 1)[0]
                parts = base.split('_')
                if len(parts) >= 3 and parts[0] == 'event':
                    ts = int(parts[2])
            except (ValueError, IndexError):
                pass
            if ts is None:
                ts = int(os.path.getmtime(fpath))
            files.append((ts, fpath))
        if len(files) <= max_keep:
            return
        files.sort(key=lambda x: x[0])
        to_delete = len(files) - max_keep
        for _, fpath in files[:to_delete]:
            os.remove(fpath)
        self.logger.info(f"清理过量截图: 删除 {to_delete} 个，保留 {max_keep} 个")

    def _generate_daily_report(self):
        """生成日报（从文件系统读取事件）"""
        events = self._collect_today_events()
        self.logger.info(f"从文件系统读取 {len(events)} 条事件")

        if not events:
            self.logger.info("今日无事件，跳过日报生成")
            return

        try:
            report_content = self.diary_generator.generate_daily_report(events)

            report_dir = self.config['directories']['daily_reports']
            os.makedirs(report_dir, exist_ok=True)

            report_file = f"{report_dir}/{datetime.now().strftime('%Y%m%d')}.md"
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(f"# {datetime.now().strftime('%Y年%m月%d日')} 家庭日记\n\n")
                f.write(report_content)

            self.logger.info(f"日报生成成功: {report_file}（共 {len(events)} 个事件）")

        except Exception as e:
            self.logger.error(f"日报生成失败: {str(e)}")

    def run(self):
        """运行主循环"""
        self.logger.info("家庭守护日记系统启动")
        self.logger.info("按 Enter 键可手动生成日记，Ctrl+C 退出")

        self.xiaomi_stream.start()
        if self.webcam_stream:
            self.webcam_stream.start()
        keyboard_thread = threading.Thread(target=self._keyboard_listener, daemon=True)
        keyboard_thread.start()

        web_port = self.config.get("web_port", 5001)
        web_server.vision_analyzer = self.vision_analyzer
        web_server.face_recognizer = self.face_recognizer
        web_server.trigger_diary = self._generate_daily_report
        web_server.event_detector = self.event_detector
        web_server.xiaomi_stream = self.xiaomi_stream
        web_server.webcam_stream = self.webcam_stream
        web_server.start_in_thread(host="0.0.0.0", port=web_port)
        self.logger.info(f"Web 界面: http://localhost:{web_port}")

        try:
            while True:
                if not self.vram_protector.throttle_if_needed():
                    time.sleep(1)
                    continue

                frame = self.xiaomi_stream.get_frame()
                if frame is None:
                    time.sleep(0.1)
                    continue

                detections = self.vision_analyzer.detect_objects(frame)

                current_time = time.time()

                # 人脸识别（YOLO 检测到人时尝试识别身份）
                face_name = ""
                has_person = any(d['class_id'] == 0 for d in detections)
                if has_person and current_time - self.last_face_check > 3:
                    last_faces = self.face_recognizer.recognize(frame)
                    if last_faces:
                        face_name = last_faces[0]['name']
                    else:
                        # HOG 未检测到脸 → 尝试人体特征匹配
                        match_name, match_sim = self.face_recognizer.match_body_feature(frame)
                        if match_name:
                            face_name = match_name
                            self.logger.debug(f"人体特征匹配: {face_name} (sim={match_sim:.3f})")
                        else:
                            # 都不匹配 → 保存待确认
                            self.face_recognizer.save_person_frame(frame)
                            face_name = "陌生人"
                    self.last_face_check = current_time
                else:
                    # 无新人脸识别时，使用上次记录的人名
                    face_name = self._last_person_name

                # 提取门区域亮度（用于开门检测）
                door_brightness = self.vision_analyzer.get_zone_brightness(frame, "入户门")

                # 事件识别（传入 face_name 和 door_brightness）
                events = self.event_detector.update(detections, frame, face_name, door_brightness)

                # 笔记本相机并行检测（电视区+入户门区）
                if self.webcam_stream:
                    webcam_frame = self.webcam_stream.get_frame()
                    if webcam_frame is not None:
                        webcam_detections = self.webcam_analyzer.detect_objects(webcam_frame)
                        # 笔记本相机独立事件识别（无门区亮度、无人脸）
                        webcam_events = self.webcam_detector.update(
                            webcam_detections, frame=webcam_frame, face_name="", door_brightness=None
                        )
                        events.extend(webcam_events)
                        # 笔记本截图
                        webcam_screenshot = len(webcam_events) > 0 or \
                            (current_time - getattr(self, '_webcam_last_screenshot', 0) >= 120)
                        if webcam_screenshot and webcam_detections:
                            self._webcam_last_screenshot = current_time
                            for wd in webcam_detections:
                                self.webcam_analyzer.save_screenshot(
                                    webcam_frame, wd, prefix="webcam", cooldown=600
                                )

                # 有人时更新记录的人名
                if face_name:
                    self._last_person_name = face_name

                # 截图触发条件：复合事件触发 或 每 30 分钟
                should_screenshot = len(events) > 0 or \
                    (current_time - getattr(self, '_last_screenshot_time', 0) >= 120)

                if should_screenshot and detections:
                    self._last_screenshot_time = current_time

                for detection in detections:
                    img_path = None
                    if should_screenshot:
                        img_path = self.vision_analyzer.save_screenshot(
                            frame, detection, cooldown=600
                        )

                self._check_daily_report()

                # 截图清理：凌晨3点（7天过期）+ 数量超阈值
                current_hour = datetime.now().hour
                if current_hour == 3 and current_time - self.last_cleanup_time > 86400:
                    self._cleanup_old_screenshots()
                    self.last_cleanup_time = current_time
                elif current_time - self.last_cleanup_time > 300:  # 每5分钟检查数量
                    import glob
                    frame_count = len(glob.glob(os.path.join(self.config['directories']['raw_frames'], '*.jpg')))
                    if frame_count > 300:
                        self._cleanup_excess_screenshots(max_keep=200)
                    self.last_cleanup_time = current_time

                time.sleep(0.1)

        except KeyboardInterrupt:
            self.logger.info("系统收到中断信号，正在关闭...")
        except Exception as e:
            self.logger.error(f"系统运行错误: {str(e)}")
        finally:
            self._running = False
            self.xiaomi_stream.stop()
            if self.webcam_stream:
                self.webcam_stream.stop()
            self.logger.info("家庭守护日记系统关闭")


if __name__ == "__main__":
    controller = HomeGuardController()
    controller.run()
