import os
import json
import time
import threading
import cv2
import numpy as np
from datetime import datetime
from flask import Flask, Response, request, send_from_directory, jsonify

app = Flask(__name__)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(PROJECT_ROOT, "data", "daily_reports")
FRAMES_DIR = os.path.join(PROJECT_ROOT, "data", "raw_frames")
CONFIG_FILE = os.path.join(PROJECT_ROOT, "config", "gpu_limits.json")
FACES_DIR = os.path.join(PROJECT_ROOT, "data", "faces")
UNKNOWN_FACES_DIR = os.path.join(PROJECT_ROOT, "data", "unknown_faces")
CORRECTIONS_FILE = os.path.join(PROJECT_ROOT, "data", "corrections.json")

# 视觉分析器引用和日记触发生成函数，由 main.py 注入
vision_analyzer = None
face_recognizer = None
trigger_diary = None
event_detector = None
xiaomi_stream = None
webcam_stream = None

# 纠错数据
_corrections = {}
if os.path.exists(CORRECTIONS_FILE):
    try:
        with open(CORRECTIONS_FILE, "r", encoding="utf-8") as _cf:
            _corrections = json.load(_cf)
    except Exception:
        _corrections = {}

# COCO 80 类别标准映射（YOLOv8n 使用）
COCO_CLASSES = {
    0: "人", 1: "自行车", 2: "车", 3: "摩托车", 4: "飞机",
    5: "巴士", 6: "火车", 7: "卡车", 8: "船", 9: "红绿灯",
    10: "消防栓", 11: "停车标志", 12: "停车计时器", 13: "长凳",
    14: "鸟", 15: "猫", 16: "狗", 17: "马", 18: "羊", 19: "牛",
    20: "大象", 21: "熊", 22: "斑马", 23: "长颈鹿", 24: "背包",
    25: "伞", 26: "手提包", 27: "领带", 28: "手提箱", 29: "飞盘",
    30: "滑雪板", 31: "滑雪双板", 32: "运动球", 33: "风筝", 34: "棒球棒",
    35: "棒球手套", 36: "滑板", 37: "冲浪板", 38: "网球拍", 39: "瓶子",
    40: "酒杯", 41: "杯子", 42: "叉子", 43: "刀", 44: "勺子",
    45: "碗", 46: "香蕉", 47: "苹果", 48: "三明治", 49: "橙子",
    50: "西兰花", 51: "胡萝卜", 52: "热狗", 53: "披萨", 54: "甜甜圈",
    55: "蛋糕", 56: "椅子", 57: "沙发", 58: "盆栽", 59: "床",
    60: "餐桌", 61: "马桶", 62: "电视", 63: "笔记本",
    64: "鼠标", 65: "遥控器", 66: "键盘", 67: "手机",
    68: "微波炉", 69: "烤箱", 70: "烤面包机", 71: "水槽",
    72: "冰箱", 73: "书", 74: "时钟", 75: "花瓶",
    76: "剪刀", 77: "泰迪熊", 78: "吹风机", 79: "牙刷"
}

STYLE = """
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #f5f5f5; color: #333; padding: 10px; max-width: 1000px;
         margin: 0 auto; }
  @media (max-width: 600px) {
    body { padding: 8px; }
    .video-stream { max-width: 100% !important; }
    .screenshots img { width: 120px !important; height: 90px !important; }
    .class-grid { grid-template-columns: repeat(auto-fill, minmax(100px, 1fr)) !important; }
    h1 { font-size: 20px !important; }
  }
  h1 { font-size: 24px; margin-bottom: 5px; }
  .date { color: #888; font-size: 14px; margin-bottom: 20px; }
  .card { background: #fff; border-radius: 12px; padding: 24px;
          margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
  .card h2 { font-size: 18px; margin-bottom: 12px; padding-bottom: 8px;
             border-bottom: 1px solid #eee; }
  .diary-content { line-height: 1.8; white-space: pre-wrap; }
  .screenshots { display: flex; flex-wrap: wrap; gap: 12px; }
  .screenshots img { width: 200px; height: 150px; object-fit: cover;
                     border-radius: 8px; cursor: pointer; }
  .screenshots img:hover { opacity: 0.8; }
  .history-item { display: block; padding: 10px 16px; color: #333;
                  text-decoration: none; border-bottom: 1px solid #f0f0f0; }
  .history-item:hover { background: #f9f9f9; }
  .video-stream { width: 100%; max-width: 640px; border-radius: 8px; }
  .empty { color: #999; text-align: center; padding: 40px; }
  .lightbox { display: none; position: fixed; top: 0; left: 0; width: 100%;
              height: 100%; background: rgba(0,0,0,0.9); z-index: 999;
              justify-content: center; align-items: center; }
  .lightbox img { max-width: 90%; max-height: 90%; }
  .lightbox:target { display: flex; }
  .nav { text-align: right; margin-bottom: 10px; }
  .nav a { color: #666; text-decoration: none; margin-left: 12px; }
  .nav a:hover { color: #333; }
  .class-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 1fr)); gap: 6px; }
  .class-grid label { display: flex; align-items: center; gap: 6px; padding: 6px 10px;
                      background: #f9f9f9; border-radius: 6px; cursor: pointer; font-size: 14px; }
  .class-grid label:hover { background: #eef; }
  .class-grid input[type=checkbox] { width: 16px; height: 16px; }
  .form-group { margin-bottom: 16px; }
  .form-group label { display: block; font-weight: 600; margin-bottom: 4px; font-size: 14px; }
  .form-group input[type=range] { width: 100%; }
  .form-group .hint { font-size: 12px; color: #888; }
  .btn { padding: 10px 24px; border: none; border-radius: 8px; cursor: pointer;
         font-size: 15px; background: #4a90d9; color: #fff; }
  .btn:hover { background: #357abd; }
  .toast { display: none; position: fixed; top: 20px; left: 50%; transform: translateX(-50%);
           background: #4caf50; color: #fff; padding: 12px 24px; border-radius: 8px; z-index: 999; }
  .zone-editor { position: relative; display: inline-block; cursor: crosshair; }
  .zone-editor canvas { position: absolute; top: 0; left: 0; }
  .zone-list { margin-top: 12px; }
  .zone-item { display: flex; align-items: center; gap: 8px; padding: 6px 0; }
  .zone-color { width: 16px; height: 16px; border-radius: 3px; }
  .zone-item button { padding: 2px 8px; border: none; border-radius: 4px;
                      background: #e74c3c; color: #fff; cursor: pointer; font-size: 12px; }
  .zone-item input { padding: 4px 8px; border: 1px solid #ddd; border-radius: 4px; width: 100px; }


  /* 事件列表样式 */
  .ev-list { max-height: 300px; overflow-y: auto; }
  .ev-item { padding: 8px 0; border-bottom: 1px solid #f5f5f5; font-size: 14px; display:flex; align-items:center; gap:6px; }
  .ev-view-btn { background:none; border:none; cursor:pointer; font-size:16px; padding:2px 4px; }
  .ev-view-btn:hover { background:#eee; border-radius:4px; }
  .ev-item:last-child { border-bottom: none; }
  .ev-time { font-weight: 700; color: #333; margin-right: 10px; }
  .ev-name { font-weight: 600; color: #1565c0; margin-right: 8px; }
  .ev-details { color: #666; }
</style>
"""

SCRIPT = """
<script>
  document.querySelectorAll('.screenshots img').forEach(img => {
    img.addEventListener('click', () => {
      const lb = document.createElement('div');
      lb.className = 'lightbox';
      lb.style.display = 'flex';
      lb.innerHTML = '<img src="' + img.src + '">';
      lb.addEventListener('click', () => lb.remove());
      document.body.appendChild(lb);
    });
  });
</script>
"""


def render_page(title, content):
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title} - 家庭守护日记</title>
  {STYLE}
</head>
<body>
  <div class="nav">
    <a href="/">首页</a>
    <a href="/settings">检测设置</a>
    <a href="/events-settings">事件设置</a>
    <a href="/zones">区域划分</a>
    <a href="/faces">人脸注册</a>
    <a href="/unknown-faces">未识别人员</a>
  </div>
  <h1>🏠 家庭守护日记</h1>
  <div class="date">{datetime.now().strftime('%Y年%m月%d日')}</div>
  {content}
  {SCRIPT}
</body>
</html>"""


@app.route("/")
def index():
    today_str = datetime.now().strftime("%Y%m%d")
    today_file = os.path.join(REPORTS_DIR, f"{today_str}.md")

    # 今日日记
    diary_html = ""
    if os.path.exists(today_file):
        with open(today_file, "r", encoding="utf-8") as f:
            diary_html = f"<div class='diary-content'>{f.read()}</div>"
    else:
        diary_html = "<div class='empty'>今日暂无日记，系统运行中检测到事件后将在此显示</div>"

    # 事件列表（按日期切换）
    events_dir = os.path.join(PROJECT_ROOT, "data", "events")
    event_dates = []
    if os.path.exists(events_dir):
        event_dates = sorted(
            [f.replace(".json", "") for f in os.listdir(events_dir) if f.endswith(".json")],
            reverse=True
        )

    # 默认显示今天
    today_str = datetime.now().strftime("%Y%m%d")
    selected_date = today_str if today_str in event_dates else (event_dates[0] if event_dates else today_str)

    events_html = ""
    if os.path.exists(events_dir):
        events_file = os.path.join(events_dir, f"{selected_date}.json")
        if os.path.exists(events_file):
            try:
                with open(events_file, "r", encoding="utf-8") as ef:
                    day_events = json.load(ef)
                if day_events:
                    ev_items = ""
                    for ev in reversed(day_events):
                        img_path = ev.get('img_path', '')
                        img_file = os.path.basename(img_path) if img_path else ''
                        view_btn = f" <button class='ev-view-btn' onclick=\"viewEventImg('/events/{img_file}')\">📷</button>" if img_file else ""
                        ev_items += f"<div class='ev-item'><span class='ev-time'>{ev['time']}</span>{view_btn} <span class='ev-name'>{ev['event']}</span> <span class='ev-details'>{ev.get('details','')}</span></div>"
                    events_html = f"<div class='ev-list'>{ev_items}</div>"
                else:
                    events_html = "<div class='empty'>该日无事件</div>"
            except Exception:
                events_html = "<div class='empty'>读取事件失败</div>"
        else:
            events_html = "<div class='empty'>该日无事件</div>"
    else:
        events_html = "<div class='empty'>事件数据目录不存在</div>"

    # 笔记本相机视频流
    global webcam_stream
    if webcam_stream and webcam_stream.is_connected():
        webcam_html = """
          <div style="flex:1;min-width:300px;">
            <h3 style="font-size:14px;color:#888;">笔记本相机（电视区+入户门）</h3>
            <img class="video-stream" src="/webcam_mjpeg" alt="笔记本相机">
          </div>
        """
    else:
        webcam_html = "<div style='color:#888;font-size:13px;'>笔记本相机未连接</div>"

    # 日期切换按钮
    date_buttons = ""
    for d in event_dates:
        try:
            label = datetime.strptime(d, "%Y%m%d").strftime("%m/%d")
        except ValueError:
            label = d
        active = "background:#4a90d9;color:#fff;" if d == selected_date else ""
        date_buttons += "<button style='padding:4px 10px;border:1px solid #ddd;border-radius:4px;cursor:pointer;font-size:13px;margin:2px;" + active + "' onclick=\"loadEvents('" + d + "')\">" + label + "</button>"

    history_html = ""
    if os.path.exists(REPORTS_DIR):
        files = sorted(
            [f for f in os.listdir(REPORTS_DIR) if f.endswith(".md")],
            reverse=True
        )
        if files:
            items = ""
            for f in files:
                date_str = f.replace(".md", "")
                try:
                    d = datetime.strptime(date_str, "%Y%m%d")
                    label = d.strftime("%Y年%m月%d日")
                except ValueError:
                    label = date_str
                items += f"<a class='history-item' href='/diary/{f}'>📄 {label}</a>"
            history_html = items
        else:
            history_html = "<div class='empty'>暂无历史日记</div>"
    else:
        history_html = "<div class='empty'>暂无历史日记</div>"

    content = f"""
      <div style="text-align:center;margin-bottom:16px;">
        <button class="btn" onclick="generateDiary()" style="font-size:16px;padding:12px 32px;">
          📝 生成今日日记
        </button>
        <span id="diaryMsg" style="display:none;color:green;margin-left:10px;"></span>
      </div>
      <script>
        async function generateDiary() {{
          const btn = event.target;
          btn.disabled = true;
          btn.textContent = '生成中…';
          const resp = await fetch('/api/generate-diary', {{method:'POST'}});
          const data = await resp.json();
          const msg = document.getElementById('diaryMsg');
          msg.style.display = 'inline';
          msg.textContent = data.message;
          btn.disabled = false;
          btn.textContent = '📝 生成今日日记';
          if (data.ok) setTimeout(() => location.reload(), 1500);
          else setTimeout(() => msg.style.display = 'none', 2000);
        }}
        function viewEventImg(path) {{ showImg(path); }}
        function showImg(src) {{
          const lb = document.createElement('div');
          lb.style.cssText = 'display:flex;position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,0.9);z-index:999;justify-content:center;align-items:center;cursor:pointer;';
          lb.innerHTML = '<img src="'+src+'" style="max-width:90%;max-height:90%;border-radius:8px;">';
          lb.addEventListener('click', () => lb.remove());
          document.body.appendChild(lb);
        }}
      </script>
      <div class="card">
        <h2>📹 实时画面</h2>
        <div style="display:flex;gap:12px;flex-wrap:wrap;">
          <div style="flex:1;min-width:300px;">
            <h3 style="font-size:14px;color:#888;">小米摄像头</h3>
            <img class="video-stream" src="/video" alt="小米摄像头">
          </div>
          {webcam_html}
        </div>
      </div>
      <div class="card">
        <h2>🎯 事件 <span style="font-size:14px;color:#888;">{selected_date}</span></h2>
        <div style="margin-bottom:12px;flex-wrap:wrap;">{date_buttons}</div>
        {events_html}
      </div>
      <script>
        async function loadEvents(date) {{
          const resp = await fetch('/api/events-by-date?date=' + date);
          const data = await resp.json();
          if (data.ok) {{
            const container = document.getElementById('eventsContainer');
            let html = "";
            if (data.events.length === 0) {{
              html = '<div class="empty">该日无事件</div>';
            }} else {{
              for (let i = data.events.length - 1; i >= 0; i--) {{
                const ev = data.events[i];
                let viewBtn = "";
                if (ev.img_path) {{
                  const imgFile = ev.img_path.split('/').pop();
                  viewBtn = ' <button class="ev-view-btn" onclick="viewEventImg(\'/events/\' + imgFile)">📷</button>';
                }}
                html += '<div class="ev-item"><span class="ev-time">' + ev.time + '</span>' + viewBtn + ' <span class="ev-name">' + ev.event + '</span> <span class="ev-details">' + (ev.details || '') + '</span></div>';
              }}
            }}
            container.innerHTML = html;
            document.getElementById('eventsDate').textContent = data.date;
            // Update button styles
            document.querySelectorAll('[data-date-btn]').forEach(btn => {{
              btn.style.background = btn.dataset.dateBtn === date ? '#4a90d9' : '';
              btn.style.color = btn.dataset.dateBtn === date ? '#fff' : '';
            }});
          }}
        }}
      </script>
      <div class="card">
        <h2>📅 今日日记</h2>
        {diary_html}
      </div>
      <div class="card">
        <h2>📂 历史日记</h2>
        {history_html}
      </div>
    """
    return render_page("首页", content)


@app.route("/diary/<filename>")
def view_diary(filename):
    filepath = os.path.join(REPORTS_DIR, filename)
    if not os.path.exists(filepath):
        return "日记不存在", 404

    with open(filepath, "r", encoding="utf-8") as f:
        diary_content = f.read()

    date_str = filename.replace(".md", "")
    try:
        d = datetime.strptime(date_str, "%Y%m%d")
        date_label = d.strftime("%Y年%m月%d日")
    except ValueError:
        date_label = date_str

    content = f"""
      <div class="card">
        <h2>📅 {date_label}</h2>
        <div class="diary-content">{diary_content}</div>
      </div>
      <a href="/" style="color:#666; text-decoration:none;">← 返回首页</a>
    """
    return render_page(date_label, content)


@app.route("/video")
def video_stream():
    """MJPEG 视频流（复用主程序共享帧，不创建独立 RTSP 连接）"""
    def generate():
        import cv2
        consecutive_no_frame = 0
        while True:
            frame = xiaomi_stream.get_shared_frame() if xiaomi_stream else None
            if frame is not None:
                consecutive_no_frame = 0
                _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
                time.sleep(0.1)
            else:
                consecutive_no_frame += 1
                if consecutive_no_frame > 300:
                    # 长时间无帧，发送占位图避免浏览器断开
                    placeholder = cv2.imread(os.path.join(FRAMES_DIR, "placeholder.jpg"))
                    if placeholder is not None:
                        _, jpeg = cv2.imencode(".jpg", placeholder, [cv2.IMWRITE_JPEG_QUALITY, 60])
                        yield (b"--frame\r\n"
                               b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
                time.sleep(0.2)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/video_single")
def video_single():
    """返回当前共享帧的单张 JPEG（用于区域划分等需要实时画面的页面）"""
    frame = xiaomi_stream.get_shared_frame() if xiaomi_stream else None
    if frame is not None:
        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Response(jpeg.tobytes(), mimetype="image/jpeg")
    # 回退：最近一张截图
    if os.path.exists(FRAMES_DIR):
        frames = sorted([f for f in os.listdir(FRAMES_DIR) if f.endswith(".jpg")], reverse=True)
        if frames:
            return send_from_directory(FRAMES_DIR, frames[0])
    return "No frame", 404


@app.route("/webcam_mjpeg")
def webcam_mjpeg():
    """笔记本相机 MJPEG 视频流"""
    def generate():
        consecutive_no_frame = 0
        while True:
            frame = webcam_stream.get_frame() if webcam_stream else None
            if frame is not None:
                consecutive_no_frame = 0
                _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
                time.sleep(0.1)
            else:
                consecutive_no_frame += 1
                if consecutive_no_frame > 300:
                    time.sleep(0.5)
                else:
                    time.sleep(0.2)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


EVENTS_DIR = os.path.join(PROJECT_ROOT, "data", "events")

@app.route("/frames/<filename>")
def serve_frame(filename):
    return send_from_directory(FRAMES_DIR, filename)

@app.route("/events/<filename>")
def serve_event_img(filename):
    return send_from_directory(EVENTS_DIR, filename)


@app.route("/faces/<filename>")
def serve_face_image(filename):
    return send_from_directory(FACES_DIR, filename)


@app.route("/api/person-profiles", methods=["GET"])
def api_get_person_profiles():
    """获取某人的所有特征条目"""
    global face_recognizer
    name = request.args.get("name", "")
    if not face_recognizer or not name:
        return jsonify({"ok": False, "message": "参数错误"}), 400
    # Reload profiles from file
    face_recognizer._load_profiles()
    profiles = face_recognizer.profiles.get(name, [])
    # Simplify each item for display
    items = []
    for item in profiles:
        if isinstance(item, dict):
            items.append({
                "encoding": True if item.get("encoding") else False,
                "body_feature_count": len(item.get("body_features", []))
            })
        else:
            items.append({"encoding": True, "body_feature_count": 0})
    return jsonify({"ok": True, "name": name, "items": items, "total": len(items)})


@app.route("/api/person-profiles", methods=["DELETE"])
def api_delete_person_profile():
    """删除某人的某个特征条目"""
    global face_recognizer
    data = request.get_json()
    name = data.get("name", "")
    index = data.get("index", -1)
    if not face_recognizer or not name or index < 0:
        return jsonify({"ok": False, "message": "参数错误"}), 400
    if name not in face_recognizer.profiles:
        return jsonify({"ok": False, "message": "人物不存在"}), 404
    items = face_recognizer.profiles[name]
    if index >= len(items):
        return jsonify({"ok": False, "message": "索引越界"}), 400
    del items[index]
    face_recognizer._save_profiles()
    # Reload runtime
    face_recognizer._load_profiles()
    return jsonify({"ok": True, "message": f"已删除 {name} 的第 {index+1} 条特征"})


@app.route("/api/status")
def api_status():
    today_str = datetime.now().strftime("%Y%m%d")
    today_file = os.path.join(REPORTS_DIR, f"{today_str}.md")

    screenshot_count = 0
    if os.path.exists(FRAMES_DIR):
        for f in os.listdir(FRAMES_DIR):
            if f.endswith((".jpg", ".jpeg", ".png")):
                file_time = os.path.getmtime(os.path.join(FRAMES_DIR, f))
                if time.strftime("%Y%m%d", time.localtime(file_time)) == today_str:
                    screenshot_count += 1

    return jsonify({
        "today_diary": os.path.exists(today_file),
        "today_screenshots": screenshot_count,
        "time": datetime.now().isoformat()
    })


@app.route("/settings")
def settings_page():
    """检测参数设置页面"""
    # 读取当前配置
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r") as f:
            cfg = json.load(f)
    else:
        cfg = {
            "detection_classes": [0, 2, 24],
            "detection_class_names": ["人", "车", "背包"],
            "yolo_confidence_threshold": 0.5,
            "inference_interval_seconds": 0.5
        }

    selected = set(cfg["detection_classes"])

    # 生成类别复选框
    checkboxes = ""
    for cid, cname in sorted(COCO_CLASSES.items()):
        checked = "checked" if cid in selected else ""
        checkboxes += f'<label><input type="checkbox" name="cls" value="{cid}" {checked}> {cname}</label>\n'

    content = f"""
      <div class="card">
        <h2>⚙️ 检测参数设置</h2>
        <form id="settingsForm" onsubmit="saveSettings(event)">
          <div class="form-group">
            <label>识别目标（勾选需要检测的类别）</label>
            <div class="class-grid">{checkboxes}</div>
          </div>
          <div class="form-group">
            <label>置信度阈值：<span id="confVal">{cfg['yolo_confidence_threshold']}</span></label>
            <input type="range" name="confidence" min="0.1" max="0.9" step="0.05"
                   value="{cfg['yolo_confidence_threshold']}"
                   oninput="document.getElementById('confVal').textContent=this.value">
            <span class="hint">数值越高越精准，但可能漏掉模糊目标</span>
          </div>
          <div class="form-group">
            <label>检测间隔：<span id="intVal">{cfg['inference_interval_seconds']}</span>秒</label>
            <input type="range" name="interval" min="0.2" max="2.0" step="0.1"
                   value="{cfg['inference_interval_seconds']}"
                   oninput="document.getElementById('intVal').textContent=this.value">
            <span class="hint">间隔越短检测越频繁，但 GPU 负载越高</span>
          </div>
          <button class="btn" type="submit">保存设置</button>
          <span id="saveMsg" style="display:none; color:green; margin-left:10px;">已保存 ✓</span>
        </form>
      </div>
      <script>
        async function saveSettings(e) {{
          e.preventDefault();
          const form = e.target;
          const classes = Array.from(form.querySelectorAll('input[name=cls]:checked')).map(c => parseInt(c.value));
          const confidence = parseFloat(form.confidence.value);
          const interval = parseFloat(form.interval.value);
          const names = classes.map(c => {{
            const label = form.querySelector(`input[name=cls][value="${{c}}"]`).parentNode.textContent.trim();
            return label;
          }});
          const resp = await fetch('/api/settings', {{
            method: 'POST',
            headers: {{'Content-Type': 'application/json'}},
            body: JSON.stringify({{detection_classes: classes, detection_class_names: names,
                                   yolo_confidence_threshold: confidence, inference_interval_seconds: interval}})
          }});
          if (resp.ok) {{
            const msg = document.getElementById('saveMsg');
            msg.style.display = 'inline';
            setTimeout(() => msg.style.display = 'none', 2000);
          }}
        }}
      </script>
    """
    return render_page("检测设置", content)


@app.route("/api/settings", methods=["POST"])
def api_save_settings():
    """保存检测参数并实时生效"""
    global vision_analyzer
    data = request.get_json()

    if not data:
        return jsonify({"error": "无效数据"}), 400

    # 处理仅更新 zones 的情况
    if "zones" in data and "detection_classes" not in data:
        if vision_analyzer:
            vision_analyzer.zones = data["zones"]
        if os.path.exists(CONFIG_FILE):
            with open(CONFIG_FILE, "r") as f:
                cfg = json.load(f)
            cfg["zones"] = data["zones"]
            with open(CONFIG_FILE, "w") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
        return jsonify({"ok": True})

    # 保存到文件（读取现有配置，避免覆盖已有字段）
    os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r") as f:
            existing = json.load(f)
    else:
        existing = {}
    zones_data = data.get("zones", [])
    existing.update({
        "frame_width": 1280,
        "frame_height": 720,
        "inference_interval_seconds": data["inference_interval_seconds"],
        "yolo_confidence_threshold": data["yolo_confidence_threshold"],
        "detection_classes": data["detection_classes"],
        "detection_class_names": data["detection_class_names"],
        "zones": zones_data
    })
    # 保留已有字段（如 max_vram_usage_gb）
    if "max_vram_usage_gb" not in data:
        existing.setdefault("max_vram_usage_gb", 7.0)
    with open(CONFIG_FILE, "w") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)

    # 实时更新 VisionAnalyzer
    if vision_analyzer:
        class_names = dict(zip(data["detection_classes"], data["detection_class_names"]))
        vision_analyzer.update_settings(
            data["detection_classes"],
            class_names,
            data["yolo_confidence_threshold"],
            data["inference_interval_seconds"],
            zones_data
        )

    return jsonify({"ok": True})


@app.route("/api/settings", methods=["GET"])
def api_get_settings():
    """获取当前检测参数"""
    if vision_analyzer:
        return jsonify(vision_analyzer.get_settings())
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r") as f:
            return jsonify(json.load(f))
    return jsonify({})


@app.route("/api/generate-diary", methods=["POST"])
def api_generate_diary():
    """手动触发生成日记"""
    global trigger_diary
    if trigger_diary:
        trigger_diary()
        return jsonify({"ok": True, "message": "日记生成已触发"})
    return jsonify({"ok": False, "message": "系统未就绪"}), 503


@app.route("/api/correct", methods=["POST"])
def api_correct():
    """人工纠错：标记识别结果是否正确"""
    global _corrections
    data = request.get_json()
    if not data or "timestamp" not in data:
        return jsonify({"ok": False, "message": "缺少 timestamp"}), 400
    ts = str(data["timestamp"])
    if data.get("ok"):
        # 标记为正确：如果有之前的纠错记录，移除
        if ts in _corrections:
            del _corrections[ts]
    elif data.get("actual"):
        _corrections[ts] = {
            "original": data.get("original", ""),
            "actual": data["actual"],
            "time": datetime.now().isoformat(),
        }
    # 持久化
    try:
        os.makedirs(os.path.dirname(CORRECTIONS_FILE), exist_ok=True)
        with open(CORRECTIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(_corrections, f, ensure_ascii=False, indent=2)
    except Exception as e:
        return jsonify({"ok": False, "message": str(e)}), 500
    return jsonify({"ok": True})


@app.route("/api/corrections", methods=["GET"])
def api_get_corrections():
    """获取所有纠错数据"""
    return jsonify(_corrections)


@app.route("/api/events", methods=["GET"])
def api_get_events():
    """获取今日事件"""
    if event_detector:
        return jsonify(event_detector.get_today_events())
    return jsonify([])


@app.route("/api/events-config", methods=["GET"])
def api_get_events_config():
    """获取事件冷却配置"""
    if event_detector:
        return jsonify(event_detector.cooldowns)
    return jsonify({}), 404


@app.route("/api/events-config", methods=["POST"])
def api_set_events_config():
    """保存事件冷却配置"""
    data = request.get_json()
    if not data or not event_detector:
        return jsonify({"ok": False}), 400
    # 将前端传入的分钟值转为秒
    cfg = {}
    for k, v in data.items():
        try:
            cfg[k] = int(v) * 60
        except (ValueError, TypeError):
            cfg[k] = event_detector.cooldowns.get(k, 1800)
    if event_detector.save_config(cfg):
        return jsonify({"ok": True})
    return jsonify({"ok": False}), 500


@app.route("/events-settings")
def events_settings_page():
    """事件冷却时间设置"""
    content = """
      <div class="card">
        <h2>⏱️ 事件冷却时间设置</h2>
        <p class="hint" style="color:#888;margin-bottom:16px;">触发一次事件后，需等待设定的时间才能再次触发同类型事件。单位：分钟</p>
        <form id="eventsConfigForm" onsubmit="saveEventsConfig(event)">
          <div id="eventsConfigFields"></div>
          <button class="btn" type="submit" style="margin-top:12px;">保存设置</button>
          <span id="evSaveMsg" style="display:none;color:green;margin-left:10px;">已保存 ✓</span>
        </form>
      </div>
      <a href="/" style="color:#666;text-decoration:none;">← 返回首页</a>
      <script>
        const eventNames = ["男主人出现","女主人出现","陌生人出现","男主人起床","女主人起床","男主人上班","女主人上班","男主人下班","女主人下班","可能在吃饭","在电脑前","猫出现","关灯","睡觉","所有人离开"];
        async function loadEventsConfig() {
          const resp = await fetch('/api/events-config');
          const cfg = await resp.json();
          const container = document.getElementById('eventsConfigFields');
          container.innerHTML = '';
          for (const name of eventNames) {
            const mins = Math.round((cfg[name] || 1800) / 60);
            container.innerHTML += `<div class="form-group"><label>${name}</label><input type="number" name="${name}" value="${mins}" min="1" max="360" style="width:100px;padding:6px;border:1px solid #ddd;border-radius:6px;"> 分钟</div>`;
          }
        }
        async function saveEventsConfig(e) {
          e.preventDefault();
          const form = e.target;
          const cfg = {};
          for (const name of eventNames) {
            cfg[name] = parseInt(form[name].value) || 30;
          }
          const resp = await fetch('/api/events-config', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(cfg)
          });
          if (resp.ok) {
            const msg = document.getElementById('evSaveMsg');
            msg.style.display = 'inline';
            setTimeout(() => msg.style.display = 'none', 2000);
          }
        }
        loadEventsConfig();
      </script>
    """
    return render_page("事件设置", content)


@app.route("/zones")
def zones_page():
    """区域可视化编辑器"""
    global vision_analyzer

    # 使用实时画面作为背景（/video_single 返回单帧 JPEG）
    bg_image = "/video_single"

    # 当前区域配置（优先 vision_analyzer，回退 gpu_limits.json）
    zones_json = "[]"
    if vision_analyzer and vision_analyzer.zones:
        import json as _json
        zones_json = _json.dumps(vision_analyzer.zones, ensure_ascii=False)
    else:
        import json as _json
        gl_path = os.path.join(PROJECT_ROOT, "config", "gpu_limits.json")
        if os.path.exists(gl_path):
            with open(gl_path, "r") as _gf:
                cfg = _json.load(_gf)
                if cfg.get("zones"):
                    zones_json = _json.dumps(cfg["zones"], ensure_ascii=False)

    colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12", "#9b59b6", "#1abc9c", "#e67e22", "#34495e"]

    content = f"""
      <div class="card">
        <h2>🗺️ 房间区域划分</h2>
        <p style="color:#888;margin-bottom:10px;">在画面上拖拽鼠标框选区域，命名后保存。人的中心点落在哪个区域就判定为在哪个房间。</p>
        <p style="color:#888;margin-bottom:10px;font-size:13px;">背景为实时画面，点击按钮可刷新。</p>
        <div class="zone-editor" id="editor">
          <img src="{bg_image}" id="bgImg" style="max-width:100%;height:auto;display:block;">
          <canvas id="zoneCanvas"></canvas>
        </div>
        <div style="margin-top:8px;">
          <button class="btn" style="padding:4px 12px;font-size:13px;" onclick="refreshBg()">🔄 刷新画面</button>
          <span id="coordInfo" style="color:#888;font-size:13px;margin-left:10px;">点击画面开始框选</span>
        </div>
        <div class="zone-list" id="zoneList"></div>
        <div style="margin-top:12px;">
          <button class="btn" onclick="saveZones()">💾 保存区域</button>
          <span id="zoneMsg" style="display:none;color:green;margin-left:10px;"></span>
        </div>
      </div>
      <script>
        const colors = {colors};
        let zones = {zones_json};
        let drawing = null; // {{x1,y1,x2,y2}}
        const img = document.getElementById('bgImg');
        const canvas = document.getElementById('zoneCanvas');
        const ctx = canvas.getContext('2d');
        const coordInfo = document.getElementById('coordInfo');

        function resizeCanvas() {{
          canvas.width = img.naturalWidth;
          canvas.height = img.naturalHeight;
          canvas.style.width = img.width + 'px';
          canvas.style.height = img.height + 'px';
          redraw();
        }}
        img.onload = resizeCanvas;
        if (img.complete) resizeCanvas();

        function refreshBg() {{
          const ts = Date.now();
          img.src = '{bg_image}?t=' + ts;
        }}

        function redraw() {{
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          zones.forEach((z, i) => {{
            ctx.strokeStyle = colors[i % colors.length];
            ctx.lineWidth = 3;
            ctx.strokeRect(z.x1, z.y1, z.x2 - z.x1, z.y2 - z.y1);
            ctx.fillStyle = colors[i % colors.length] + '30';
            ctx.fillRect(z.x1, z.y1, z.x2 - z.x1, z.y2 - z.y1);
            ctx.fillStyle = colors[i % colors.length];
            ctx.font = 'bold 14px sans-serif';
            ctx.fillText(z.name, z.x1 + 4, z.y1 + 18);
          }});
          if (drawing) {{
            ctx.strokeStyle = '#ff0';
            ctx.lineWidth = 2;
            ctx.setLineDash([6, 3]);
            ctx.strokeRect(drawing.x1, drawing.y1, drawing.x2 - drawing.x1, drawing.y2 - drawing.y1);
            ctx.setLineDash([]);
          }}
          updateList();
        }}

        function getPos(e) {{
          const rect = img.getBoundingClientRect();
          const scaleX = img.naturalWidth / rect.width;
          const scaleY = img.naturalHeight / rect.height;
          return {{x: Math.round((e.clientX - rect.left) * scaleX), y: Math.round((e.clientY - rect.top) * scaleY)}};
        }}

        canvas.addEventListener('mousedown', e => {{
          const p = getPos(e);
          drawing = {{x1: p.x, y1: p.y, x2: p.x, y2: p.y}};
          coordInfo.textContent = `起点: (${{p.x}}, ${{p.y}})`;
        }});
        canvas.addEventListener('mousemove', e => {{
          if (!drawing) return;
          const p = getPos(e);
          drawing.x2 = p.x; drawing.y2 = p.y;
          coordInfo.textContent = `框选: (${{drawing.x1}},${{drawing.y1}}) → (${{p.x}},${{p.y}})`;
          redraw();
        }});
        canvas.addEventListener('mouseup', e => {{
          if (!drawing) return;
          const p = getPos(e);
          drawing.x2 = p.x; drawing.y2 = p.y;
          // 确保 x1<x2, y1<y2
          if (drawing.x1 > drawing.x2) [drawing.x1, drawing.x2] = [drawing.x2, drawing.x1];
          if (drawing.y1 > drawing.y2) [drawing.y1, drawing.y2] = [drawing.y2, drawing.y1];
          const name = prompt('区域名称（如：厨房、客厅、卧室）：', '区域' + (zones.length + 1));
          if (name && Math.abs(drawing.x2 - drawing.x1) > 10) {{
            zones.push({{name, x1: drawing.x1, y1: drawing.y1, x2: drawing.x2, y2: drawing.y2}});
          }}
          drawing = null;
          redraw();
        }});

        function updateList() {{
          document.getElementById('zoneList').innerHTML = zones.map((z, i) =>
            `<div class="zone-item">
              <div class="zone-color" style="background:${{colors[i % colors.length]}}"></div>
              <input value="${{z.name}}" onchange="zones[${{i}}].name=this.value;redraw()">
              <span style="font-size:12px;color:#888;">(${{z.x1}},${{z.y1}})-(${{z.x2}},${{z.y2}})</span>
              <button onclick="zones.splice(${{i}},1);redraw()">删除</button>
            </div>`
          ).join('');
        }}

        async function saveZones() {{
          const resp = await fetch('/api/settings', {{
            method: 'POST',
            headers: {{'Content-Type': 'application/json'}},
            body: JSON.stringify({{zones: zones}})
          }});
          if (resp.ok) {{
            const msg = document.getElementById('zoneMsg');
            msg.style.display = 'inline';
            msg.textContent = '已保存 ✓';
            setTimeout(() => msg.style.display='none', 2000);
          }}
        }}
      </script>
    """
    return render_page("区域划分", content)


@app.route("/faces")
def faces_page():
    """人脸注册页面（展示已确认人员聚合）"""
    global face_recognizer
    persons = []
    manual_names = []
    if face_recognizer:
        persons = face_recognizer.get_registered_persons()
        if os.path.exists(FACES_DIR):
            manual_names = [os.path.splitext(f)[0] for f in os.listdir(FACES_DIR)
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    persons_html = ""
    if persons:
        cards = ""
        for p in persons:
            badge_face = f"<span style='color:#1565c0;font-size:12px;'>{p['face_count']} 张人脸</span>" if p['face_count'] else ""
            badge_body = f"<span style='color:#e91e63;font-size:12px;'>{p['body_count']} 个人体特征</span>" if p['body_count'] else ""
            badges = " ".join(filter(None, [badge_face, badge_body]))
            emoji = "&#x1F468;" if p['name'] == '男主人' else "&#x1F469;"
            expand_id = "profile-" + p['name']
            cards += f"""<div style='text-align:center;padding:12px;'>
  <div style='width:120px;height:120px;border-radius:50%;background:#e3f2fd;display:flex;align-items:center;justify-content:center;margin:0 auto;font-size:48px;'>
    {emoji}
  </div>
  <div style='margin-top:8px;font-weight:600;font-size:16px;'>{p['name']}</div>
  <div style='margin-top:4px;'>{badges}</div>
  <div style='margin-top:8px;'>
    <button style='font-size:12px;background:none;border:1px solid #ddd;border-radius:4px;padding:2px 8px;cursor:pointer;' onclick="toggleProfile('{p['name']}')">展开 &#x25BC;</button>
  </div>
  <div id='{expand_id}' style='display:none;margin-top:12px;text-align:left;background:#f9f9f9;border-radius:8px;padding:12px;max-height:400px;overflow-y:auto;'>
    <p style='font-size:13px;color:#888;margin-bottom:8px;'>点击删除单条，确认后将重新加载特征库。</p>
    <div id='items-{p["name"]}'></div>
    <button class='btn' style='padding:6px 16px;font-size:13px;background:#e74c3c;margin-top:8px;' onclick="loadPersonProfiles('{p['name']}')">加载特征列表</button>
  </div>
</div>"""
        persons_html = "<div style='display:flex;flex-wrap:wrap;gap:20px;justify-content:center;margin-top:8px;'>" + cards + "</div>"
    else:
        persons_html = "<div class='empty'>暂无已确认人员，请先在「未识别人员」页面确认身份</div>"

    manual_html = ""
    if manual_names:
        manual_html = "<div style='display:flex;flex-wrap:wrap;gap:12px;margin-top:8px;'>"
        for name in manual_names:
            manual_html += '<div style="text-align:center;"><img src="/faces/' + name + '.jpg" style="width:100px;height:100px;object-fit:cover;border-radius:8px;" onerror="this.src=\'data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 width=%22100%22 height=%22100%22><rect fill=%22%23ddd%22 width=%22100%22 height=%22100%22/><text x=%2225%22 y=%2255%22>🤷</text></svg>\'"><br><span style="font-size:12px;">' + name + '</span></div>'
        manual_html += "</div>"

    content_inner = f"""
      <div class="card">
        <h2>&#x1F464; 已确认人员</h2>
        <p style="color:#888;margin-bottom:12px;">以下人员已通过身份确认，系统会使用人脸特征 + 人体特征（HSV 颜色直方图）综合识别。</p>
        {persons_html}
      </div>
      <div class="card">
        <h2>&#x1F464; 手动注册人脸</h2>
        <p style="color:#888;margin-bottom:12px;">将照片放到 <code>data/faces/</code> 目录下，文件名即姓名。例如：<code>data/faces/张三.jpg</code></p>
        <h3 style="margin-bottom:8px;">已注册 ({len(manual_names)})</h3>
        {manual_html if manual_html else '<div class="empty">暂无手动注册，放置照片后自动出现</div>'}
        <h3 style="margin:16px 0 8px;">从当前画面注册</h3>
        <div style="display:flex;gap:8px;align-items:center;">
          <input id="faceName" placeholder="输入姓名" style="padding:8px;border:1px solid #ddd;border-radius:6px;font-size:14px;">
          <button class="btn" onclick="captureFace()">&#x1F4F7; 拍摄并注册</button>
        </div>
        <div id="captureResult" style="margin-top:8px;"></div>
      </div>
      <script>
        function toggleProfile(name) {{
          const el = document.getElementById('profile-' + name);
          el.style.display = el.style.display === 'none' ? 'block' : 'none';
        }}
        async function loadPersonProfiles(name) {{
          const resp = await fetch('/api/person-profiles?name=' + encodeURIComponent(name));
          const data = await resp.json();
          const container = document.getElementById('items-' + name);
          if (!data.ok) {{ container.innerHTML = '<div style="color:red;">加载失败</div>'; return; }}
          let html = "";
          data.items.forEach((item, i) => {{
            const hasEnc = item.encoding ? '✅' : '❌';
            const bodyCount = item.body_features ? item.body_features.length : 0;
            html += '<div style="padding:6px 8px;margin:4px 0;background:#fff;border-radius:4px;display:flex;justify-content:space-between;align-items:center;font-size:13px;">' +
              '<span>#' + i + ' 人脸:' + hasEnc + ' 人体特征:' + bodyCount + '个</span>' +
              '<button style="font-size:11px;padding:2px 8px;background:#e74c3c;color:#fff;border:none;border-radius:3px;cursor:pointer;" onclick="deletePersonItem(' + String.fromCharCode(39) + name + String.fromCharCode(39) + ',' + i + ')">删除</button>' +
              '</div>';
          }});
          container.innerHTML = html;
        }}
        async function deletePersonItem(name, index) {{
          if (!confirm('确定删除该特征？')) return;
          const resp = await fetch('/api/person-profiles', {{
            method: 'DELETE',
            headers: {{'Content-Type': 'application/json'}},
            body: JSON.stringify({{name, index}})
          }});
          const data = await resp.json();
          if (data.ok) loadPersonProfiles(name);
        }}
        function toggleGroup(filename) {{
          const el = document.getElementById('group-' + filename);
          el.style.display = el.style.display === 'none' ? 'block' : 'none';
        }}
        async function captureFace() {{
          const name = document.getElementById('faceName').value.trim();
          if (!name) return alert('请输入姓名');
          const resp = await fetch('/api/register-face', {{
            method: 'POST',
            headers: {{'Content-Type': 'application/json'}},
            body: JSON.stringify({{name}})
          }});
          const data = await resp.json();
          document.getElementById('captureResult').innerHTML =
            data.ok ? `<span style="color:green;">✓ ${{data.message}}</span>` :
                      `<span style="color:red;">✗ ${{data.message}}</span>`;
        }}
      </script>
    """
    return render_page("人脸注册", content_inner)



@app.route("/api/register-face", methods=["POST"])
def api_register_face():
    """拍照并注册人脸"""
    global face_recognizer
    if not face_recognizer:
        return jsonify({"ok": False, "message": "人脸识别未就绪"}), 503

    data = request.get_json()
    name = data.get("name", "").strip()
    if not name:
        return jsonify({"ok": False, "message": "请输入姓名"}), 400

    frame = xiaomi_stream.get_shared_frame() if xiaomi_stream else None
    if frame is None:
        return jsonify({"ok": False, "message": "摄像头无画面"}), 503

    ok, msg = face_recognizer.register_face(frame, name)
    return jsonify({"ok": ok, "message": msg})


@app.route("/unknown-faces")
def unknown_faces_page():
    """待确认人脸页面（分组去重展示）"""
    global face_recognizer
    pending = []
    if face_recognizer:
        pending = face_recognizer.get_pending_faces()

    pending_html = ""
    if pending:
        cards = ""
        for p in pending:
            ts_str = datetime.fromtimestamp(p['timestamp']).strftime("%m-%d %H:%M") if p['timestamp'] else ""
            count_badge = f"<span style='background:#e53935;color:#fff;padding:2px 8px;border-radius:10px;font-size:12px;margin-left:6px;'>{p['count']} 帧</span>" if p.get('count', 1) > 1 else ""
            cover_src = "/unknown-faces-img/" + p['image'] if p.get('image') else ""
            cover_img = '<img src="' + cover_src + '" style="width:200px;height:150px;object-fit:cover;border-radius:8px;cursor:pointer;" onclick="toggleGroup(\'' + p['filename'] + '\')">' if cover_src else '<span style="color:#ccc;">无截图</span>'

            # 组内成员缩略图
            members_html = ""
            for m in p.get("members", []):
                m_img = "/unknown-faces-img/" + m['image']
                members_html += '<div style="display:inline-block;margin:4px;"><img src="' + m_img + '" style="width:100px;height:75px;object-fit:cover;border-radius:6px;cursor:pointer;" onclick="showImg(\'' + m_img + '\')"><br><div style="display:flex;gap:2px;margin-top:2px;"><button style="font-size:10px;padding:2px 4px;background:#1565c0;color:#fff;border:none;border-radius:3px;cursor:pointer;" onclick="confirmPerson(\'' + m['filename'] + '\',\'男主人\')">&#x1F468;</button><button style="font-size:10px;padding:2px 4px;background:#e91e63;color:#fff;border:none;border-radius:3px;cursor:pointer;" onclick="confirmPerson(\'' + m['filename'] + '\',\'女主人\')">&#x1F469;</button><button style="font-size:10px;padding:2px 4px;background:#999;color:#fff;border:none;border-radius:3px;cursor:pointer;" onclick="markStranger(\'' + m['filename'] + '\')">&#x274C;</button></div></div>'

            group_id = "group-" + p['filename']
            cards += """<div class='card' style='margin-bottom:16px;'>
  <div style='display:flex;gap:16px;align-items:center;'>
    """ + cover_img + """
    <div style="flex:1;">
      <div style='font-size:14px;font-weight:600;'>""" + ts_str + """ """ + count_badge + """ <button style='font-size:12px;background:none;border:1px solid #ddd;border-radius:4px;padding:2px 8px;cursor:pointer;margin-left:8px;' onclick="toggleGroup('""" + p['filename'] + """')">展开 &#x25BC;</button></div>
      <div style='margin-top:12px;display:flex;gap:8px;flex-wrap:wrap;'>
        <button class='btn' style='padding:8px 20px;font-size:14px;background:#1565c0;' onclick="confirmPerson('""" + p['filename'] + """', '男主人')">&#x1F468; 全部男主人</button>
        <button class='btn' style='padding:8px 20px;font-size:14px;background:#e91e63;' onclick="confirmPerson('""" + p['filename'] + """', '女主人')">&#x1F469; 全部女主人</button>
        <button class='btn' style='padding:8px 20px;font-size:14px;background:#999;' onclick="markStranger('""" + p['filename'] + """')">&#x274C; 全部陌生人</button>
      </div>
      <span id='msg-""" + p['filename'] + """' style='display:none;color:green;margin-top:8px;font-size:13px;'></span>
      <div id='""" + group_id + """' style='display:none;margin-top:16px;padding-top:16px;border-top:1px solid #eee;max-height:400px;overflow-y:auto;'>
        """ + members_html + """
      </div>
    </div>
  </div>
</div>"""
        pending_html = cards
    else:
        pending_html = "<div class='empty'>暂无待确认人脸，系统会在识别到未知人脸时自动采集</div>"

    content_html = """
      <div class='card'>
        <h2>&#x1F50D; 待确认人脸</h2>
        <p style='color:#888;margin-bottom:12px;'>系统按人体特征相似度自动分组，每组显示 1 张代表图 + 出现帧数。点击按钮确认身份。</p>
      </div>
      """ + pending_html + """
      <script>
        function toggleGroup(filename) {
          const el = document.getElementById('group-' + filename);
          if (el.style.display === 'none') {
            el.style.display = 'block';
          } else {
            el.style.display = 'none';
          }
        }
        async function confirmPerson(filename, name) {
          const resp = await fetch('/api/confirm-person', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({filename: filename, name: name})
          });
          const data = await resp.json();
          const msg = document.getElementById('msg-' + filename);
          msg.style.display = 'inline';
          msg.textContent = data.ok ? '&#x2713; ' + data.message : '&#x274C; ' + data.message;
          if (data.ok) setTimeout(() => location.reload(), 500);
          else setTimeout(() => msg.style.display = 'none', 3000);
        }
        async function markStranger(filename) {
          const resp = await fetch('/api/mark-stranger', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({filename: filename})
          });
          const data = await resp.json();
          if (data.ok) location.reload();
        }
      </script>
    """
    return render_page("待确认人脸", content_html)


@app.route("/api/confirm-person", methods=["POST"])
def api_confirm_person():
    global face_recognizer
    data = request.get_json()
    filename = data.get("filename", "")
    name = data.get("name", "").strip()
    if not filename or not name:
        return jsonify({"ok": False, "message": "参数不完整"}), 400
    if not face_recognizer:
        return jsonify({"ok": False, "message": "识别器未就绪"}), 503

    # 先一次性收集所有要确认的文件名，再批量处理（避免中间重新聚类导致组散掉）
    pending = face_recognizer.get_pending_faces()
    to_confirm = [filename]
    for group in pending:
        if group.get("filename") == filename:
            for m in group.get("members", []):
                fn = m if isinstance(m, str) else m.get("filename", "")
                if fn:
                    to_confirm.append(fn)
            break

    # 调试日志
    print(f"[confirm] Requested: {filename}, to_confirm count: {len(to_confirm)}")

    total = 0
    for fn in to_confirm:
        meta_path = os.path.join(UNKNOWN_FACES_DIR, f"{fn}.json")
        img_path = os.path.join(UNKNOWN_FACES_DIR, f"{fn}.jpg")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                encoding = meta.get("encoding")
                body_feat = meta.get("body_feature")
                if encoding is None and os.path.exists(img_path):
                    full_frame = cv2.imread(img_path)
                    if full_frame is not None:
                        body_feat = face_recognizer._extract_hsv_feature(full_frame)
                elif encoding is not None and os.path.exists(img_path):
                    full_frame = cv2.imread(img_path)
                    if full_frame is not None:
                        body_feat = face_recognizer._extract_hsv_feature(full_frame)

                item = {"encoding": encoding}
                if body_feat:
                    item["body_features"] = [body_feat]

                if name not in face_recognizer.profiles:
                    face_recognizer.profiles[name] = []
                face_recognizer.profiles[name].append(item)

                if encoding:
                    face_recognizer.known_encodings.append(np.array(encoding))
                    face_recognizer.known_names.append(name)
                if body_feat:
                    if name not in face_recognizer.body_features:
                        face_recognizer.body_features[name] = []
                    face_recognizer.body_features[name].append(body_feat)

                if os.path.exists(meta_path):
                    os.remove(meta_path)
                if os.path.exists(img_path):
                    os.remove(img_path)
                total += 1
            except Exception as e:
                print(f"[confirm] Error for {fn}: {e}")
        else:
            print(f"[confirm] Missing meta for {fn}")

    print(f"[confirm] Total confirmed: {total}")
    face_recognizer._save_profiles()
    return jsonify({"ok": True, "message": f"已确认 {total} 帧 → {name}"})


@app.route("/api/mark-stranger", methods=["POST"])
def api_mark_stranger():
    global face_recognizer
    data = request.get_json()
    filename = data.get("filename", "")
    if not face_recognizer:
        return jsonify({"ok": False, "message": "识别器未就绪"}), 503

    # 删除整个组（代表图 + 所有相似成员）
    pending = face_recognizer.get_pending_faces()
    to_delete = [filename]
    for group in pending:
        if group.get("filename") == filename:
            to_delete.extend(group.get("members", []))
            break

    total = 0
    for fn in to_delete:
        if face_recognizer.mark_stranger(fn):
            total += 1

    return jsonify({"ok": True, "message": f"已标记 {total} 帧为陌生人"})


def start_server(host="0.0.0.0", port=5000):
    """启动 Web 服务器（阻塞）"""
    print(f"🌐 Web 界面已启动: http://localhost:{port}")
    app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)


def start_in_thread(host="0.0.0.0", port=5000):
    """在后台线程中启动 Web 服务器"""
    thread = threading.Thread(
        target=start_server,
        args=(host, port),
        daemon=True
    )
    thread.start()
    return thread


if __name__ == "__main__":
    start_server()
