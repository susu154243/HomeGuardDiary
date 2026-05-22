import os
import json
import time
import cv2
import logging
import numpy as np
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont


class EventDetector:
    """事件识别：基于连续检测 + 规则推断 + 人脸识别 + 门区亮度监控"""

    # 检测框颜色 (B, G, R)
    _CLASS_COLORS = {
        0: (0, 0, 255),       # 人 - 红
        15: (255, 0, 0),      # 猫 - 蓝
        24: (0, 255, 0),      # 背包 - 绿
        39: (200, 200, 0),    # 瓶子 - 青
        41: (255, 100, 0),    # 杯子 - 橘
        42: (200, 200, 0),    # 叉子 - 青
        43: (255, 100, 0),    # 刀 - 橘
        44: (128, 0, 128),    # 勺子 - 紫
        55: (0, 128, 255),    # 蛋糕 - 橙
        56: (128, 0, 128),    # 椅子 - 紫
        59: (255, 0, 255),    # 床 - 品红
        60: (0, 255, 255),    # 餐桌 - 黄
        63: (0, 0, 200),      # 笔记本 - 深红
        64: (0, 200, 0),      # 鼠标 - 浅绿
        65: (200, 0, 200),    # 遥控器 - 品红
        66: (200, 200, 200),  # 键盘 - 灰
        67: (255, 255, 0),    # 手机 - 柠檬
        68: (128, 0, 0),      # 微波炉 - 暗红
        71: (0, 128, 128),    # 水槽 - 深青
        72: (0, 0, 128),      # 冰箱 - 深蓝
        73: (139, 69, 19),    # 书 - 棕
    }
    _CLASS_NAMES = {
        0: "人", 15: "猫", 24: "背包", 39: "瓶子", 41: "杯子",
        42: "叉子", 43: "刀", 44: "勺子", 55: "蛋糕", 56: "椅子",
        59: "床", 60: "餐桌", 63: "笔记本", 64: "鼠标",
        65: "遥控器", 66: "键盘", 67: "手机", 68: "微波炉",
        71: "水槽", 72: "冰箱", 73: "书"
    }

    DEFAULT_CONFIG = {
        "男主人出现": 1800,
        "女主人出现": 1800,
        "陌生人出现": 1800,
        "男主人上班": 0,
        "女主人上班": 0,
        "男主人下班": 0,
        "女主人下班": 0,
        "可能在吃饭": 7200,
        "在电脑前": 3600,
        "猫出现": 600,
        "关灯": 1800,
        "睡觉": 7200,
        "所有人离开": 1800,
        # 区域事件
        "男主人回房": 0,
        "女主人回房": 0,
        "男主人去厨房": 1800,
        "女主人去厨房": 1800,
        "陌生人去厨房": 1800,
        "男主人去餐桌": 1800,
        "女主人去餐桌": 1800,
        "陌生人去餐桌": 1800,
    }

    WAKE_EVENTS = {"男主人起床", "女主人起床"}
    WORK_EVENTS = {"男主人上班", "女主人上班", "男主人下班", "女主人下班"}
    DAILY_EVENTS = {"男主人起床", "女主人起床", "男主人上班", "女主人上班", "男主人下班", "女主人下班"}

    def __init__(self, events_dir=None, config_path=None):
        self.logger = logging.getLogger(__name__)
        self.events_dir = events_dir or os.path.join(
            os.path.dirname(__file__), "..", "data", "events")
        os.makedirs(self.events_dir, exist_ok=True)

        # 加载冷却配置
        self.config_path = config_path or os.path.join(
            os.path.dirname(__file__), "..", "data", "events_config.json")
        self.cooldowns = self._load_config()

        # 状态追踪
        self.person_history = []      # 最近 60 帧是否有人
        self.detection_classes = []   # 最近 60 帧的类别集合
        self.brightness_history = []  # 最近 5 帧的平均亮度
        self.last_events = {}         # 上次触发事件的时间戳

        # 持续状态计时
        self.dining_since = None
        self.working_since = None
        self.lights_off_since = None
        self.sleep_candidate_since = None
        self._empty_since = None

        # 5 点后起床标记（每日重置）
        self._woke_up_today = set()

        # 门区域亮度监控
        self._door_brightness_history = []
        self._door_opened = False
        self._last_person_at_door = ""

        # 记录
        self._events_today = []
        self._last_detections = []  # 最近一次检测框
        self._load_today_events()
        self.logger.info("事件识别模块就绪（人脸识别+门区监控）")

    def _load_config(self):
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                    for k, v in self.DEFAULT_CONFIG.items():
                        if k not in cfg:
                            cfg[k] = v
                    return cfg
            except Exception:
                pass
        return dict(self.DEFAULT_CONFIG)

    def save_config(self, cfg):
        """保存冷却配置（Web 调用）"""
        try:
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
            self.cooldowns = cfg
            return True
        except Exception as e:
            self.logger.error(f"保存事件配置失败: {e}")
            return False

    def _load_today_events(self):
        date_str = datetime.now().strftime("%Y%m%d")
        filepath = os.path.join(self.events_dir, f"{date_str}.json")
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    self._events_today = json.load(f)
            except Exception:
                self._events_today = []

    def _put_chinese_text(self, img, text, pos, color=(255, 255, 255), font_size=20):
        """用 PIL 在 OpenCV 图像上绘制中文"""
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", font_size)
        except Exception:
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", font_size)
            except Exception:
                font = ImageFont.load_default()
        draw.text(pos, text, font=font, fill=(color[2], color[1], color[0]))
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def _record_event(self, event_name, details="", frame=None, detections=None):
        ts = time.time()
        time_str = time.strftime("%H:%M", time.localtime(ts))
        date_str = datetime.now().strftime("%Y%m%d")

        entry = {
            "time": time_str,
            "timestamp": int(ts),
            "event": event_name,
            "details": details,
        }

        # 保存事件截图（在 frame 上画检测框和事件标签）
        if frame is not None:
            img_path = os.path.join(self.events_dir, f"{date_str}_{int(ts)}.jpg")
            try:
                shot = frame.copy()
                dets = detections or self._last_detections
                for d in dets:
                    bbox = d.get('bbox')
                    if bbox:
                        x1, y1, x2, y2 = [int(v) for v in bbox]
                        cls_id = d.get('class_id', 0)
                        color = self._CLASS_COLORS.get(cls_id, (0, 255, 255))
                        cv2.rectangle(shot, (x1, y1), (x2, y2), color, 2)
                        cname = self._CLASS_NAMES.get(cls_id, f'ID{cls_id}')
                        conf = d.get('confidence', 0)
                        # 检测框标签：用 PIL 绘制中文
                        label = f"{cname} {conf:.0%}"
                        shot = self._put_chinese_text(shot, label, (x1, max(0, y1 - 25)), color=(255, 255, 255), font_size=16)
                # 事件名称标签（左上角，用 PIL 绘制中文）
                shot = self._put_chinese_text(shot, event_name, (10, 8), color=(255, 255, 255), font_size=22)
                cv2.putText(shot, time_str, (10, shot.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.imwrite(img_path, shot)
                entry["img_path"] = img_path
            except Exception as e:
                self.logger.error(f"保存事件截图失败: {e}")

        self._events_today.append(entry)

        filepath = os.path.join(self.events_dir, f"{date_str}.json")
        try:
            tmp_path = filepath + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._events_today, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, filepath)
        except Exception as e:
            self.logger.error(f"写入事件失败: {e}")

        self.last_events[event_name] = ts
        self.logger.info(f"事件触发: {time_str} - {event_name}（{details}）")

    def _can_trigger(self, event_name):
        # 起床/上班/下班事件：每日一次，不受冷却限制
        if event_name in self.WAKE_EVENTS or event_name in self.WORK_EVENTS:
            return event_name not in self.last_events
        last = self.last_events.get(event_name, 0)
        cooldown = self.cooldowns.get(event_name, 1800)
        return time.time() - last > cooldown

    def _calc_brightness(self, frame):
        """计算画面平均亮度（灰度均值）"""
        if frame is None:
            return 0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(gray.mean())

    def _reset_wake_up_flag_if_new_day(self):
        """检查是否跨天，跨天则重置今日状态"""
        today = datetime.now().strftime("%Y%m%d")
        if getattr(self, "_last_check_date", None) != today:
            self._woke_up_today = set()
            self._last_events = {}
            self._events_today = []
            self.dining_since = None
            self.working_since = None
            self.lights_off_since = None
            self.sleep_candidate_since = None
            self._empty_since = None
            self._door_brightness_history = []
            self._door_opened = False
            self._last_person_at_door = ""
            self.person_history = []
            self.detection_classes = []
            self.brightness_history = []
            self._last_check_date = today
            self._load_today_events()
            self.logger.info(f"跨天重置，已加载 {today} 事件")

    def _check_door_open(self):
        """门区域亮度突增检测：连续 3 帧较前 5 帧均值上升 >50%"""
        if len(self._door_brightness_history) < 8:
            return False
        recent_avg = sum(self._door_brightness_history[-3:]) / 3
        older_avg = sum(self._door_brightness_history[:-5]) / max(1, len(self._door_brightness_history) - 5)
        if older_avg > 0 and recent_avg > older_avg * 1.5:
            if not self._door_opened:
                self._door_opened = True
                self._door_open_time = time.time()
                return True
        else:
            self._door_opened = False
        # 门开状态超过 5 分钟自动重置，防止状态泄漏
        if self._door_opened and hasattr(self, '_door_open_time'):
            if time.time() - self._door_open_time > 300:
                self._door_opened = False
        return False

    def update(self, detections, frame=None, face_name="", door_brightness=None):
        """每帧调用，检测事件。返回本次触发的事件列表。"""
        self._reset_wake_up_flag_if_new_day()
        self._last_detections = detections  # 缓存当前帧检测结果

        triggered = []
        current_time = time.time()
        current_hour = datetime.now().hour
        is_weekday = datetime.now().weekday() < 5

        # 门区域亮度监控
        if door_brightness is not None:
            self._door_brightness_history.append(door_brightness)
            if len(self._door_brightness_history) > 10:
                self._door_brightness_history.pop(0)

        door_opened = self._check_door_open()

        # 记录门开时出现的人名
        has_person = any(d['class_id'] == 0 for d in detections)
        if has_person and door_opened and face_name in ("男主人", "女主人"):
            self._last_person_at_door = face_name

        # 当前帧信息
        has_cat = any(d['class_id'] == 15 for d in detections)
        has_dining_table = any(d['class_id'] == 60 for d in detections)
        has_cutlery = any(d['class_id'] in [42, 43, 44] for d in detections)
        has_computer = any(d['class_id'] in [63, 64, 65, 66] for d in detections)
        has_bed = any(d['class_id'] == 59 for d in detections)
        has_fridge = any(d['class_id'] == 72 for d in detections)

        # 区域判定
        person_zone = ""
        for d in detections:
            if d['class_id'] == 0:
                person_zone = d.get('zone', '')
                break

        # 更新历史
        self.person_history.append(has_person)
        if len(self.person_history) > 60:
            self.person_history.pop(0)

        class_set = set(d['class_id'] for d in detections)
        self.detection_classes.append(class_set)
        if len(self.detection_classes) > 60:
            self.detection_classes.pop(0)

        # 亮度
        brightness = self._calc_brightness(frame)
        self.brightness_history.append(brightness)
        if len(self.brightness_history) > 5:
            self.brightness_history.pop(0)

        # ---- 事件判断 ----

        # 1. 人物出现（区分男女主人/陌生人）
        was_person = self.person_history[-2] if len(self.person_history) >= 2 else False
        if has_person and not was_person:
            if face_name in ("男主人", "女主人"):
                if current_hour >= 5 and face_name not in self._woke_up_today:
                    event_name = f"{face_name}起床"
                    self._woke_up_today.add(face_name)
                    if self._can_trigger(event_name):
                        self._record_event(event_name, "5 点后首次检测到", frame, detections)
                        triggered.append(event_name)
                else:
                    event_name = f"{face_name}出现"
                    if self._can_trigger(event_name):
                        self._record_event(event_name, "检测到人员活动", frame, detections)
                        triggered.append(event_name)
            else:
                if self._can_trigger("陌生人出现"):
                    self._record_event("陌生人出现", "检测到未知人员", frame, detections)
                    triggered.append("陌生人出现")

        # 2. 上班事件（工作日 9 点前，开门 + 人离开）
        if is_weekday and current_hour < 9 and door_opened and self._last_person_at_door:
            # 人离开：门开了但当前帧无人
            if not has_person and self._last_person_at_door in ("男主人", "女主人"):
                event_name = f"{self._last_person_at_door}上班"
                if self._can_trigger(event_name):
                    self._record_event(event_name, f"工作日{current_hour}点前开门后人离开", frame, detections)
                    triggered.append(event_name)
                    self._last_person_at_door = ""

        # 3. 下班事件（工作日 16~21 点，开门 + 人出现）
        if is_weekday and current_hour >= 16 and door_opened:
            if face_name in ("男主人", "女主人"):
                event_name = f"{face_name}下班"
                if self._can_trigger(event_name):
                    self._record_event(event_name, f"工作日{current_hour}点后开门", frame, detections)
                    triggered.append(event_name)

        # 4. 猫出现
        if has_cat and self._can_trigger("猫出现"):
            self._record_event("猫出现", "摄像头画面中发现猫", frame, detections)
            triggered.append("猫出现")

        # 5. 所有人离开（所有目标消失 > 3 分钟）
        if not detections:
            if self._empty_since is None:
                self._empty_since = current_time
            elif current_time - self._empty_since > 180 and self._can_trigger("所有人离开"):
                self._record_event("所有人离开", "所有检测目标消失超过 3 分钟", frame, detections)
                triggered.append("所有人离开")
                self._empty_since = None
        else:
            self._empty_since = None

        # 6. 可能在吃饭（人 + 餐桌 + 餐具，持续 5 分钟）
        if has_person and has_dining_table and has_cutlery:
            if self.dining_since is None:
                self.dining_since = current_time
            elif current_time - self.dining_since > 300 and self._can_trigger("可能在吃饭"):
                self._record_event("可能在吃饭", "人、餐桌、餐具同时出现超过 5 分钟", frame, detections)
                triggered.append("可能在吃饭")
        else:
            self.dining_since = None

        # 7. 在电脑前（人 + 电脑相关，持续 3 分钟）
        if has_person and has_computer:
            if self.working_since is None:
                self.working_since = current_time
            elif current_time - self.working_since > 180 and self._can_trigger("在电脑前"):
                self._record_event("在电脑前", "人、电脑设备同时出现超过 3 分钟", frame, detections)
                triggered.append("在电脑前")
        else:
            self.working_since = None

        # 8. 关灯（亮度下降 >60%）
        if len(self.brightness_history) >= 5:
            recent_avg = sum(self.brightness_history[-3:]) / 3
            older_avg = sum(self.brightness_history[:2]) / 2
            if older_avg > 0 and recent_avg < older_avg * 0.4:
                if not self.lights_off_since:
                    self.lights_off_since = current_time
                elif current_time - self.lights_off_since > 60 and self._can_trigger("关灯"):
                    self._record_event("关灯", f"画面亮度从 {older_avg:.0f} 降至 {recent_avg:.0f}", frame, detections)
                    triggered.append("关灯")
            else:
                self.lights_off_since = None

        # 9. 睡觉（22 点后 + 关灯 + 无人，持续 10 分钟）
        is_night = current_hour >= 22
        if is_night and self.lights_off_since and not has_person:
            if not self.sleep_candidate_since:
                self.sleep_candidate_since = current_time
            elif current_time - self.sleep_candidate_since > 600 and self._can_trigger("睡觉"):
                self._record_event("睡觉", "22 点后关灯且无人员活动超过 10 分钟", frame, detections)
                triggered.append("睡觉")
        else:
            self.sleep_candidate_since = None

        # 10. 区域事件：回房/去厨房/去餐桌
        if face_name in ("男主人", "女主人", "陌生人") and person_zone:
            # 10a. 回房（卧室通道检测到人 + 床同时出现）
            if person_zone == "卧室与洗手间通道" and has_bed:
                event_name = f"{face_name}回房"
                if self._can_trigger(event_name):
                    self._record_event(event_name, "卧室通道检测到人+床", frame, detections)
                    triggered.append(event_name)

            # 10b. 去厨房（厨房区域检测到人）
            elif person_zone == "厨房":
                event_name = f"{face_name}去厨房"
                if self._can_trigger(event_name):
                    self._record_event(event_name, "厨房区域检测到人员活动", frame, detections)
                    triggered.append(event_name)

            # 10c. 去餐桌区（餐桌区检测到人 + 餐桌）
            elif person_zone == "餐桌区" and has_dining_table:
                event_name = f"{face_name}去餐桌"
                if self._can_trigger(event_name):
                    self._record_event(event_name, "餐桌区检测到人+餐桌", frame, detections)
                    triggered.append(event_name)

        return triggered

    def get_today_events(self):
        return list(self._events_today)
