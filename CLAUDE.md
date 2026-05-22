# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 用户规则（最高优先级）

用户是编程新手且不懂英文，所有输出必须全中文，必须解释专业名词，严禁直接甩英文报错信息，要给出翻译和傻瓜式解决方案。

## 项目概述

HomeGuardDiary（家庭守护日记）是一套基于 Python 的家庭监控与自动化日记系统。它连接 RTSP 摄像头（小米摄像头），用 YOLOv8 实时检测画面中的物体，可选启用人脸识别，然后定时调用本地大语言模型（LLM）将一天的事件总结成自然语言日记。提供 Flask 网页仪表盘查看实时画面和历史日记。

## 常用命令

```bash
# 进入项目目录
cd /home/susu/HomeGuardDiary

# 激活虚拟环境
source .venv/bin/activate

# 安装依赖（如果还没装）
pip install -r requirements-omen3050.txt

# 启动程序
python3 main.py
```

## 架构概览

程序启动后，`main.py` 中的 `HomeGuardController.run()` 会同时跑三条线程：

1. **RTSP 拉流线程** — `core/stream_handler.py`（`XiaomiStream`）持续从摄像头拉取视频帧
2. **Flask Web 服务线程** — `web_server.py` 在端口 5000 上提供网页仪表盘
3. **主循环** — 不断取帧 → GPU 检测物体（YOLOv8）→ 可选人脸识别（CPU）→ 保存截图 → 累积事件

每天 23:50（或手动按回车键触发）调用 LLM 将当天事件生成日记，保存为 Markdown 文件到 `data/daily_reports/YYYYMMDD.md`。

## 核心模块

| 文件 | 职责 |
|------|------|
| `main.py` | 程序入口，`HomeGuardController` 类管理所有子模块和主循环 |
| `web_server.py` | Flask 网页服务器，提供仪表盘、视频流、设置页面、REST API |
| `core/stream_handler.py` | RTSP 拉流，持续取帧并缩放为 1280x720 |
| `core/vision_processor.py` | 用 YOLOv8 在 GPU 上做物体检测，支持按类别/置信度过滤，区域判定，截图去重 |
| `core/face_recognizer.py` | 用 face_recognition 库在 CPU 上做 HOG 人脸识别，支持网页端注册人脸 |
| `core/scene_analyzer.py` | 把检测到的物体类别发给 LLM，推断当前场景在发生什么活动 |
| `core/diary_engine.py` | 调用 LLM 生成中文日记，如果 LLM 不可用则回退到规则模式 |
| `core/gpu_guardian.py` | 监控 GPU 显存（VRAM），空闲不足 0.8GB 时暂停推理，防止 RTX 3050 爆显存 |

## 配置文件

| 文件 | 内容 |
|------|------|
| `config/config.yaml` | 主配置：摄像头 RTSP 地址、LLM 接口地址、模型名、温度参数、数据目录、日记生成时间 |
| `config/camera.yaml` | 摄像头具体参数：IP、端口、分辨率（1280x720, 15 FPS） |
| `config/gpu_limits.json` | 检测白名单（19 类：人/车/猫/杯子/手机等）、置信度阈值（0.55）、推理间隔（2 秒）、区域定义 |
| `config/prompt_template.j2` | Jinja2 模板，定义发给 LLM 的系统提示词和用户消息格式 |

## 运行前提

- 小米摄像头通过 RTSP 推流（默认地址 `rtsp://127.0.0.1:8554/xiaomi`）
- 本地运行 llama-server 提供 OpenAI 兼容接口（默认 `http://127.0.0.1:8080/v1`）
- NVIDIA 显卡 + CUDA（目标 RTX 3050 4GB）
- Python 虚拟环境 `.venv/` 中已安装所有依赖

## 注意事项

- 人脸识别依赖 `face_recognition` 库，但该库未写入 `requirements-omen3050.txt`，需手动安装
- 本项目没有自动化测试和构建系统，属于个人开发工具，改动时保持简洁，不必过度工程化
