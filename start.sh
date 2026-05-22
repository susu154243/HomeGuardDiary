#!/bin/bash
# HomeGuard 启动脚本
cd /home/susu/HomeGuardDiary
source .venv/bin/activate
exec python -u main.py >> /tmp/hg_full.log 2>&1
