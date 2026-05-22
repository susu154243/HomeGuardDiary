from ultralytics import YOLO
import cv2
import time
import logging


class VisionAnalyzer:
    """视觉分析器，负责物体检测、截图去重、动态间隔"""

    # 不同类别用不同颜色 (B, G, R)
    _CLASS_COLORS = {
        0: (0, 0, 255),       # 人 - 红
        1: (255, 0, 0),       # 自行车 - 蓝
        2: (0, 128, 255),     # 车 - 橙
        24: (0, 255, 0),      # 背包 - 绿
        39: (200, 200, 0),    # 瓶子 - 青
        41: (255, 100, 0),    # 杯子 - 橘
        56: (128, 0, 128),    # 椅子 - 紫
        60: (0, 255, 255),    # 餐桌 - 黄
        63: (0, 0, 200),      # 笔记本 - 深红
        64: (0, 200, 0),      # 鼠标 - 浅绿
        65: (200, 0, 200),    # 遥控器 - 品红
        66: (200, 200, 200),  # 键盘 - 灰
        67: (255, 255, 0),    # 手机 - 柠檬
        72: (128, 0, 0),      # 冰箱 - 暗红
    }

    def __init__(self, model_path='./models/yolov8n.pt', target_classes=None,
                 class_names=None, confidence=0.5, interval=0.5, zones=None):
        self.model = YOLO(model_path)
        self.target_classes = target_classes if target_classes is not None else [0, 2, 24]
        self.class_names = class_names if class_names is not None else {
            0: '人', 2: '车', 24: '背包'
        }
        self.confidence = confidence
        self.detection_interval = interval
        self.zones = zones or []
        self.logger = logging.getLogger(__name__)
        self.last_detection_time = 0
        self._last_screenshot = {}
        self._last_detection = {}
        self.screenshots_dir = "./data/raw_frames"
        self._load_last_screenshot_times()
        self._stable_count = {}
        self._dynamic_interval = interval
        self._person_detected = False

    def _load_last_screenshot_times(self):
        """从已有截图文件恢复冷却状态"""
        import os
        if not os.path.exists(self.screenshots_dir):
            return
        for fname in os.listdir(self.screenshots_dir):
            parts = fname.replace('.jpg','').replace('.png','').split('_')
            if len(parts) >= 3 and parts[0] == 'event':
                try:
                    cls_id = int(parts[1])
                    ts = int(parts[2])
                    if ts > self._last_screenshot.get(cls_id, 0):
                        self._last_screenshot[cls_id] = ts
                except (ValueError, IndexError):
                    pass

    def _bbox_similar(self, bbox1, bbox2, threshold=0.15):
        """判断两个框是否相似"""
        if not bbox1 or not bbox2:
            return False
        cx1, cy1 = (bbox1[0] + bbox1[2]) / 2, (bbox1[1] + bbox1[3]) / 2
        cx2, cy2 = (bbox2[0] + bbox2[2]) / 2, (bbox2[1] + bbox2[3]) / 2
        w1, h1 = bbox1[2] - bbox1[0], bbox1[3] - bbox1[1]
        w2, h2 = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]
        avg_w = (w1 + w2) / 2
        avg_h = (h1 + h2) / 2
        if avg_w == 0 or avg_h == 0:
            return True
        dx = abs(cx1 - cx2) / avg_w
        dy = abs(cy1 - cy2) / avg_h
        return dx < threshold and dy < threshold

    def detect_objects(self, frame):
        """检测目标物体（智能去重 + 动态间隔）"""
        current_time = time.time()
        if current_time - self.last_detection_time < self._dynamic_interval:
            return []

        try:
            results = self.model(frame, classes=self.target_classes, conf=self.confidence,
                                 device='cpu', half=False, verbose=False)
            detections = []
            has_person = False
            changed_count = 0

            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    bbox = box.xyxy[0].cpu().numpy().tolist()
                    if cls_id == 0:
                        has_person = True

                    prev = self._last_detection.get(cls_id)
                    if prev and self._bbox_similar(bbox, prev.get('bbox')):
                        self._stable_count[cls_id] = self._stable_count.get(cls_id, 0) + 1
                    else:
                        self._stable_count[cls_id] = 0
                        changed_count += 1

                    self._last_detection[cls_id] = {'bbox': bbox, 'confidence': conf}
                    detections.append({
                        'class_id': cls_id,
                        'confidence': conf,
                        'bbox': bbox,
                        'zone': self.get_zone(bbox),
                        'timestamp': current_time,
                        'stable': self._stable_count.get(cls_id, 0) > 0
                    })

            # 动态间隔（适配 YOLO26n ~10ms/帧）
            if has_person:
                self._dynamic_interval = 0.2
                self._idle_start = current_time  # 重置空闲计时
            elif changed_count == 0 and len(detections) > 0:
                self._dynamic_interval = min(self._dynamic_interval + 0.5, 3.0)
                self._idle_start = getattr(self, '_idle_start', current_time)
            elif len(detections) == 0:
                idle_since = getattr(self, '_idle_start', current_time)
                elapsed = current_time - idle_since
                self._dynamic_interval = 30.0 if elapsed > 600 else 3.0
            else:
                # 新目标出现：从当前间隔渐进降回初始值，而非直接跳变
                target = self.detection_interval
                if self._dynamic_interval > target:
                    self._dynamic_interval = max(target, self._dynamic_interval - 1.0)
                else:
                    self._dynamic_interval = target
                self._idle_start = current_time  # 重置空闲计时

            self.last_detection_time = current_time
            return detections

        except Exception as e:
            self.logger.error(f"目标检测出错：{str(e)}")
            return []

    def save_screenshot(self, frame, detection, prefix="event", cooldown=600):
        """截图（固定10分钟冷却，在图上画识别框和标签）"""
        class_id = detection['class_id']
        timestamp = detection['timestamp']
        last_ts = self._last_screenshot.get(class_id, 0)
        if timestamp - last_ts < cooldown:
            return None
        self._last_screenshot[class_id] = timestamp
        try:
            img_path = f"./data/raw_frames/{prefix}_{class_id}_{int(timestamp)}.jpg"
            # 在截图上画识别框和标签（copy 避免修改原始帧）
            shot = frame.copy()
            x1, y1, x2, y2 = [int(v) for v in detection['bbox']]
            conf = detection.get('confidence', 0)
            color = self._CLASS_COLORS.get(class_id, (0, 255, 255))
            cv2.rectangle(shot, (x1, y1), (x2, y2), color, 2)
            class_name = self.get_class_name(class_id)
            label = f"{class_name} {conf:.0%}"
            # 标签背景（半透明黑底）
            t_w, t_h = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(shot, (x1, y1 - 20), (x1 + t_w + 4, y1), color, -1)
            cv2.putText(shot, label, (x1 + 2, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imwrite(img_path, shot)
            return img_path
        except Exception as e:
            self.logger.error(f"截图保存出错：{str(e)}")
            return None

    def get_zone(self, bbox):
        """根据检测框中心点判断所在区域"""
        if not self.zones or not bbox or len(bbox) < 4:
            return "其他"
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        for zone in self.zones:
            if zone['x1'] <= cx <= zone['x2'] and zone['y1'] <= cy <= zone['y2']:
                return zone['name']
        return "其他"

    def get_zone_brightness(self, frame, zone_name):
        """获取指定区域名称的平均亮度（灰度均值）"""
        if frame is None or not self.zones:
            return None
        for zone in self.zones:
            if zone.get('name') == zone_name:
                x1, y1, x2, y2 = int(zone['x1']), int(zone['y1']), int(zone['x2']), int(zone['y2'])
                roi = frame[y1:y2, x1:x2]
                if roi.size == 0:
                    return None
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                return float(gray.mean())
        return None

    def get_class_name(self, class_id):
        """获取类别名称"""
        return self.class_names.get(class_id, f'类别{class_id}')

    def update_settings(self, target_classes, class_names, confidence, interval, zones=None):
        """运行时更新检测参数"""
        self.target_classes = target_classes
        self.class_names = class_names
        self.confidence = confidence
        self.detection_interval = interval
        if zones is not None:
            self.zones = zones

    def get_settings(self):
        """获取当前检测参数"""
        return {
            'detection_classes': self.target_classes,
            'detection_class_names': [self.class_names.get(c, f'类别{c}') for c in self.target_classes],
            'yolo_confidence_threshold': self.confidence,
            'inference_interval_seconds': self._dynamic_interval,
            'zones': self.zones,
            'person_active': self._person_detected
        }
