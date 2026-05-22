import os
import re
import json
import time
import logging
import numpy as np
import cv2
import face_recognition


class FaceRecognizer:
    """被动学习式人脸识别：自动采集未匹配人脸，用户确认后加入人物库
    支持 HSV 人体特征辅助识别（人脸失败时补充匹配）"""

    PENDING_DIR = "data/unknown_faces"
    PROFILES_FILE = "data/body_profiles.json"
    HSV_BINS = (8, 8, 4)  # H, S, V 直方图 bin 数
    MAX_PROFILE_ITEMS = 20  # 每人最多保留的特征条目数

    def __init__(self, faces_dir="data/faces", tolerance=0.5):
        self.faces_dir = faces_dir
        self.tolerance = tolerance
        self.logger = logging.getLogger(__name__)
        os.makedirs(self.PENDING_DIR, exist_ok=True)
        self.known_names = []
        self.known_encodings = []
        self.profiles = {}         # {"男主人": [{"encoding": [...], "body_features": [[...], ...]}, ...]}
        self.body_features = {}    # {"男主人": [feat1, feat2, ...]} 运行内存
        self._load_faces()
        self._load_profiles()

    # ────────────────── HSV 人体特征 ──────────────────

    def _extract_hsv_feature(self, frame):
        """从整帧提取 HSV 颜色直方图作为人体/环境特征
        返回归一化后的展平直方图列表（维度 = 8*8*4 = 256）"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, self.HSV_BINS,
                            [0, 180, 0, 256, 0, 256])
        hist = cv2.normalize(hist, None).flatten()
        return hist.tolist()

    def _hist_cosine_sim(self, h1, h2):
        """余弦相似度 (0~1)"""
        a = np.array(h1, dtype=np.float64)
        b = np.array(h2, dtype=np.float64)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if norm == 0:
            return 0.0
        return float(np.dot(a, b) / norm)

    def match_body_feature(self, frame, threshold=0.92):
        """人体特征匹配：当人脸失败时，用 HSV 直方图匹配已知人物
        返回 (name, similarity) 或 (None, 0)"""
        feat = self._extract_hsv_feature(frame)
        best_name, best_sim = None, 0.0
        for name, features in self.body_features.items():
            for stored in features:
                sim = self._hist_cosine_sim(feat, stored)
                if sim > best_sim:
                    best_sim = sim
                    best_name = name
        if best_sim >= threshold:
            return best_name, best_sim
        return None, best_sim

    # ────────────────── 加载 / 保存 ──────────────────

    def _load_faces(self):
        """加载所有注册人脸"""
        os.makedirs(self.faces_dir, exist_ok=True)
        self.known_names = []
        self.known_encodings = []
        for fname in sorted(os.listdir(self.faces_dir)):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            name = os.path.splitext(fname)[0]
            path = os.path.join(self.faces_dir, fname)
            try:
                img = face_recognition.load_image_file(path)
                encodings = face_recognition.face_encodings(img)
                if encodings:
                    self.known_encodings.append(encodings[0])
                    self.known_names.append(name)
                    self.logger.info(f"已注册人脸：{name}")
                else:
                    self.logger.warning(f"{fname} 中未检测到人脸，跳过")
            except Exception as e:
                self.logger.warning(f"加载 {fname} 失败：{e}")
        self.logger.info(f"人脸识别就绪，已注册 {len(self.known_names)} 人")

    def _load_profiles(self):
        """加载学习后的特征库（人脸特征 + 人体特征）"""
        if os.path.exists(self.PROFILES_FILE):
            try:
                with open(self.PROFILES_FILE, "r") as f:
                    self.profiles = json.load(f)
                # 清理 None 条目（旧版本删除 bug 导致）
                for name in list(self.profiles.keys()):
                    self.profiles[name] = [item for item in self.profiles[name] if item is not None]
                # 截断超限条目
                for name in list(self.profiles.keys()):
                    items = self.profiles[name]
                    if len(items) > self.MAX_PROFILE_ITEMS:
                        removed = len(items) - self.MAX_PROFILE_ITEMS
                        self.profiles[name] = items[-self.MAX_PROFILE_ITEMS:]
                        self.logger.warning(f"{name} 特征库膨胀：{len(items)} 条，已丢弃最旧 {removed} 条，保留 {self.MAX_PROFILE_ITEMS} 条")
                for name, items in self.profiles.items():
                    for item in items:
                        # 兼容旧格式（纯 encoding 数组）和新格式（dict）
                        if isinstance(item, dict):
                            enc = np.array(item.get("encoding", []))
                            bf = item.get("body_features", [])
                        else:
                            enc = np.array(item)
                            bf = []
                        if enc.size > 0:
                            self.known_encodings.append(enc)
                            self.known_names.append(name)
                        if bf:
                            if name not in self.body_features:
                                self.body_features[name] = []
                            self.body_features[name].extend(bf)
                self.logger.info(f"已加载 {len(self.profiles)} 个人物，"
                                 f"共 {len(self.known_encodings)} 个人脸特征，"
                                 f"{sum(len(v) for v in self.body_features.values())} 个人体特征")
                # 如果有截断发生，立即写回文件
                self._save_profiles()
            except Exception as e:
                self.logger.error(f"加载特征库失败: {e}")
                self.profiles = {}

    def _save_profiles(self):
        """保存特征库（自动截断超限条目）"""
        try:
            # 保存前先截断每人超过 MAX_PROFILE_ITEMS 的条目
            for name in list(self.profiles.keys()):
                items = [item for item in self.profiles[name] if item is not None]
                if len(items) > self.MAX_PROFILE_ITEMS:
                    self.profiles[name] = items[-self.MAX_PROFILE_ITEMS:]
            with open(self.PROFILES_FILE, "w") as f:
                json.dump(self.profiles, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.error(f"保存特征库失败: {e}")

    def reload(self):
        """重新加载人脸库"""
        self._load_faces()
        self._load_profiles()

    def cleanup_profiles(self, max_items=None):
        """清理膨胀的特征库，每人最多保留 max_items 条（默认取最新的）"""
        if max_items is None:
            max_items = self.MAX_PROFILE_ITEMS
        changed = False
        for name in list(self.profiles.keys()):
            items = [item for item in self.profiles[name] if item is not None]
            if len(items) > max_items:
                self.profiles[name] = items[-max_items:]
                changed = True
                self.logger.info(f"清理 {name}: {len(items)} → {max_items} 条")
        if changed:
            self._save_profiles()
            # 重建运行内存
            self.body_features.clear()
            for name, items in self.profiles.items():
                for item in items:
                    if isinstance(item, dict):
                        bf = item.get("body_features", [])
                        if bf:
                            if name not in self.body_features:
                                self.body_features[name] = []
                            self.body_features[name].extend(bf)

    # ────────────────── 识别 ──────────────────

    def recognize(self, frame):
        """识别帧中人脸。返回 [{name, bbox, encoding}, ...]。未匹配时自动保存待确认。"""
        h, w = frame.shape[:2]
        if w > 640:
            scale = 640 / w
            small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        else:
            small = frame
            scale = 1.0

        rgb = small[:, :, ::-1]

        try:
            locations = face_recognition.face_locations(rgb, model="hog")
            encodings = face_recognition.face_encodings(rgb, locations)
        except Exception as e:
            self.logger.error(f"人脸检测出错：{e}")
            return []

        if not encodings:
            return []

        results = []
        for (top, right, bottom, left), encoding in zip(locations, encodings):
            scale_back = w / 640 if w > 640 else 1.0
            top, right, bottom, left = (
                int(top * scale_back), int(right * scale_back),
                int(bottom * scale_back), int(left * scale_back)
            )

            if self.known_encodings:
                distances = face_recognition.face_distance(self.known_encodings, encoding)
                min_dist = distances.min()
                if min_dist <= self.tolerance:
                    idx = distances.argmin()
                    name = self.known_names[idx]
                else:
                    # 人脸未匹配，尝试人体特征
                    name = None
                    self._save_pending(encoding, frame, left, top, right, bottom)
            else:
                name = None
                self._save_pending(encoding, frame, left, top, right, bottom)

            if name is None:
                results.append({
                    "name": "未识别",
                    "bbox": [left, top, right, bottom],
                    "encoding": encoding,
                })
            else:
                results.append({
                    "name": name,
                    "bbox": [left, top, right, bottom],
                    "encoding": encoding,
                })
        return results

    def _save_pending(self, encoding, frame, left, top, right, bottom):
        """保存未匹配的人脸到待确认目录"""
        ts = int(time.time())
        counter = 0
        while os.path.exists(os.path.join(self.PENDING_DIR, f"{ts}_{counter}.jpg")):
            counter += 1
        filename = f"{ts}_{counter}"
        img_path = os.path.join(self.PENDING_DIR, f"{filename}.jpg")
        meta_path = os.path.join(self.PENDING_DIR, f"{filename}.json")

        try:
            # 裁剪人脸区域保存（缩略版 200px 宽）
            face_img = frame[max(0, top):min(frame.shape[0], bottom),
                             max(0, left):min(frame.shape[1], right)]
            if face_img.size > 0:
                if face_img.shape[1] > 200:
                    ratio = 200 / face_img.shape[1]
                    face_img = cv2.resize(face_img, (200, int(face_img.shape[0] * ratio)))
                cv2.imwrite(img_path, face_img)

            with open(meta_path, "w") as f:
                json.dump({
                    "encoding": encoding.tolist(),
                    "bbox": [left, top, right, bottom],
                    "timestamp": ts,
                }, f)
            self.logger.info(f"未识别人脸已保存: {img_path}")
        except Exception as e:
            self.logger.error(f"保存未识别人脸失败: {e}")

    # ────────────────── 确认 / 陌生人 ──────────────────

    def confirm_person(self, filename, person_name):
        """用户确认：将待确认的人脸/人体帧加入指定人物的特征库"""
        if person_name not in ("男主人", "女主人"):
            return False, "人物名称无效"

        meta_path = os.path.join(self.PENDING_DIR, f"{filename}.json")
        img_path = os.path.join(self.PENDING_DIR, f"{filename}.jpg")

        if not os.path.exists(meta_path):
            return False, "文件不存在"

        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)

            encoding = meta.get("encoding")
            body_feat = None

            # 如果是完整帧（HOG 未检测到脸的情况），提取人体特征
            if encoding is None and os.path.exists(img_path):
                full_frame = cv2.imread(img_path)
                if full_frame is not None:
                    body_feat = self._extract_hsv_feature(full_frame)
            elif encoding is not None:
                # 有人脸编码的情况，也提取整帧的人体特征
                if os.path.exists(img_path):
                    full_frame = cv2.imread(img_path)
                    if full_frame is not None:
                        body_feat = self._extract_hsv_feature(full_frame)

            item = {"encoding": encoding}
            if body_feat is not None:
                item["body_features"] = [body_feat]

            if person_name not in self.profiles:
                self.profiles[person_name] = []
            self.profiles[person_name].append(item)

            # 限制特征条目数，超出时丢弃最旧的
            if len(self.profiles[person_name]) > self.MAX_PROFILE_ITEMS:
                removed = len(self.profiles[person_name]) - self.MAX_PROFILE_ITEMS
                self.profiles[person_name] = self.profiles[person_name][-self.MAX_PROFILE_ITEMS:]
                self.logger.info(f"{person_name} 特征超限，已丢弃最旧 {removed} 条")

            # 加入运行内存
            if encoding:
                enc = np.array(encoding)
                self.known_encodings.append(enc)
                self.known_names.append(person_name)
            if body_feat:
                if person_name not in self.body_features:
                    self.body_features[person_name] = []
                self.body_features[person_name].append(body_feat)

            self._save_profiles()

            # 清理待确认文件
            os.remove(meta_path)
            if os.path.exists(img_path):
                os.remove(img_path)

            self.logger.info(f"已确认 {filename} → {person_name}")
            return True, f"已添加到 {person_name}"
        except Exception as e:
            self.logger.error(f"确认失败: {e}")
            return False, str(e)

    def mark_stranger(self, filename):
        """标记为陌生人，删除待确认文件"""
        meta_path = os.path.join(self.PENDING_DIR, f"{filename}.json")
        img_path = os.path.join(self.PENDING_DIR, f"{filename}.jpg")
        try:
            for p in [meta_path, img_path]:
                if os.path.exists(p):
                    os.remove(p)
            return True
        except Exception as e:
            self.logger.error(f"删除待确认失败: {e}")
            return False

    # ────────────────── 待确认列表（分组去重） ──────────────────

    def get_pending_faces(self):
        """获取待确认的人脸列表（按人体特征相似度聚类分组）"""
        pending = []
        if not os.path.exists(self.PENDING_DIR):
            return pending

        # 加载所有待确认项
        items = []
        for fname in sorted(os.listdir(self.PENDING_DIR)):
            if not fname.endswith(".json"):
                continue
            base = fname.rsplit(".", 1)[0]
            meta_path = os.path.join(self.PENDING_DIR, fname)
            img_path = os.path.join(self.PENDING_DIR, f"{base}.jpg")
            if not os.path.exists(img_path):
                continue
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                # 提取人体特征
                frame = cv2.imread(img_path)
                feat = self._extract_hsv_feature(frame) if frame is not None else None
                items.append({
                    "filename": base,
                    "image": f"{base}.jpg",
                    "timestamp": meta.get("timestamp", 0),
                    "feature": feat,
                })
            except Exception:
                continue

        if not items:
            return pending

        # 按特征相似度聚类分组
        clusters = []  # [[{item, sim}, ...], ...]
        for item in items:
            placed = False
            for cluster in clusters:
                rep_feat = cluster[0]["feature"]
                if item["feature"] and rep_feat:
                    sim = self._hist_cosine_sim(item["feature"], rep_feat)
                    if sim > 0.95:  # 高相似度视为同一人
                        cluster.append({**item, "sim": sim})
                        placed = True
                        break
            if not placed:
                clusters.append([{**item, "sim": 1.0}])

        # 每组取时间最新的一张为代表，附带成员缩略图列表
        for cluster in clusters:
            cluster.sort(key=lambda x: x["timestamp"], reverse=True)
            rep = cluster[0]
            members = []
            for c in cluster[1:]:
                members.append({
                    "filename": c["filename"],
                    "image": c["image"],
                    "timestamp": c["timestamp"],
                })
            pending.append({
                "filename": rep["filename"],
                "image": rep["image"],
                "timestamp": rep["timestamp"],
                "count": len(cluster),
                "members": members,
            })

        pending.sort(key=lambda x: x["timestamp"], reverse=True)
        return pending

    # ────────────────── 辅助方法 ──────────────────

    def save_person_frame(self, frame):
        """HOG 未检测到脸时，保存当前帧供用户手动确认（缩略版 640px 宽）"""
        ts = int(time.time())
        counter = 0
        while os.path.exists(os.path.join(self.PENDING_DIR, f"{ts}_{counter}.jpg")):
            counter += 1
        filename = f"{ts}_{counter}"
        img_path = os.path.join(self.PENDING_DIR, f"{filename}.jpg")
        meta_path = os.path.join(self.PENDING_DIR, f"{filename}.json")
        try:
            # 缩略版保存（640px 宽）
            if frame.shape[1] > 640:
                ratio = 640 / frame.shape[1]
                frame = cv2.resize(frame, (640, int(frame.shape[0] * ratio)))
            cv2.imwrite(img_path, frame)

            body_feat = self._extract_hsv_feature(frame)
            with open(meta_path, "w") as f:
                json.dump({
                    "encoding": None,
                    "bbox": [],
                    "timestamp": ts,
                    "body_feature": body_feat,
                    "note": "HOG未检测到脸，保存人体帧供手动确认"
                }, f)
            self.logger.info(f"未检测到脸的人体帧已保存: {img_path}")
        except Exception as e:
            self.logger.error(f"保存人体帧失败: {e}")

    def register_face(self, frame, name):
        """从摄像头帧注册新人脸"""
        name = os.path.basename(name)
        if not re.match(r'^[一-\u9fff\w]+$', name):
            return False, "姓名只能包含中英文和数字"
        rgb = frame[:, :, ::-1]
        encodings = face_recognition.face_encodings(rgb)
        if not encodings:
            return False, "未检测到人脸，请正对摄像头"
        self.known_encodings.append(encodings[0])
        self.known_names.append(name)
        path = os.path.join(self.faces_dir, f"{name}.jpg")
        cv2.imwrite(path, frame)
        self.logger.info(f"注册人脸成功：{name} \u2192 {path}")
        return True, path

    def get_registered_persons(self):
        """获取已注册人物列表及特征数量（用于人脸注册页聚合展示）"""
        persons = []
        for name in sorted(self.profiles.keys()):
            items = self.profiles[name]
            face_count = sum(1 for it in items if isinstance(it, dict) and it.get("encoding"))
            body_count = sum(len(it.get("body_features", []))
                            for it in items if isinstance(it, dict))
            persons.append({
                "name": name,
                "face_count": face_count,
                "body_count": body_count,
                "total": len(items),
            })
        return persons
