#!/bin/bash
# HomeGuard 看门狗：监控 llama-server + go2rtc + main.py
# 使用 flock 保证单实例，避免重复启动

LOG="/tmp/hg_watchdog.log"
HG_DIR="/home/susu/HomeGuardDiary"
HG_VENV="$HG_DIR/.venv"
GO2RTC_BIN="windows"  # go2rtc 运行在 Windows 上，由 Windows 任务计划管理
GO2RTC_CONF="N/A"
LLAMA_BIN="$HOME/llama.cpp/build/bin/llama-server"
LLAMA_MODEL="$HOME/llama.cpp/models/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
LLAMA_MMPROJ="$HOME/llama.cpp/models/mmproj-BF16.gguf"
INTERVAL=10

# PID 文件
LOCK_FILE="/tmp/hg_watchdog.lock"
LLAMA_PID_FILE="/tmp/hg_llama.pid"
GO2RTC_PID_FILE="/tmp/hg_go2rtc.pid"
HG_PID_FILE="/tmp/hg_main.pid"

log() {
    echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"
}

# 检查 PID 对应的进程是否存活（go2rtc 改为检查端口，因为运行在 Windows）
is_alive() {
    local pid_file="$1"
    # go2rtc 运行在 Windows，检查 API
    if [ "$pid_file" = "$GO2RTC_PID_FILE" ]; then
        curl -sf http://127.0.0.1:1984/api/streams >/dev/null 2>&1
        return $?
    fi
    if [ ! -f "$pid_file" ]; then
        return 1
    fi
    local pid
    pid=$(cat "$pid_file" 2>/dev/null)
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

# 清理无效 PID 文件
cleanup_pid() {
    rm -f "$1" 2>/dev/null
}

check_and_start() {
    local pid_file="$1"
    local start_func="$2"
    local name="$3"

    if is_alive "$pid_file"; then
        return 0
    fi
    cleanup_pid "$pid_file"
    log "[$name] 进程不存在，重启..."
    $start_func "$pid_file"
}

start_llama() {
    local pid_file="$1"
    # 先确认端口 8080 未被占用
    if ss -tlnp | grep -q ":8080 "; then
        log "[llama-server] 端口 8080 已被占用，尝试获取 PID"
        local pid
        pid=$(ss -tlnp | grep ":8080 " | grep -oP 'pid=\K[0-9]+' | head -1)
        if [ -n "$pid" ]; then
            echo "$pid" > "$pid_file"
            log "[llama-server] 已有实例 PID=$pid，跳过启动"
            return 0
        fi
    fi
    log "[llama-server] 启动中..."
    nohup "$LLAMA_BIN" \
        -m "$LLAMA_MODEL" \
        --mmproj "$LLAMA_MMPROJ" \
        -c 2048 -ngl 99 --port 8080 \
        >> /tmp/llama.log 2>&1 &
    echo $! > "$pid_file"
    log "[llama-server] PID: $!"
    sleep 10  # 等模型加载
}

start_go2rtc() {
    local pid_file="$1"
    # go2rtc 运行在 Windows 上，通过 API 检查（mirrored 模式下 ss 看不到 Windows 进程）
    if curl -sf http://127.0.0.1:1984/api/streams >/dev/null 2>&1; then
        log "[go2rtc] Windows 版运行中（API 正常）"
        return 0
    fi
    log "[go2rtc] API 不通，请检查 Windows go2rtc 是否运行"
}

start_homeguard() {
    local pid_file="$1"
    if ss -tlnp | grep -q ":5001 "; then
        local pid
        pid=$(ss -tlnp | grep ":5001 " | grep -oP 'pid=\K[0-9]+' | head -1)
        if [ -n "$pid" ]; then
            echo "$pid" > "$pid_file"
            log "[HomeGuard] 已有实例 PID=$pid，跳过启动"
            return 0
        fi
    fi
    log "[HomeGuard] 启动中..."
    cd "$HG_DIR"
    source "$HG_VENV/bin/activate"
    nohup python -u main.py >> /tmp/hg_full.log 2>&1 &
    echo $! > "$pid_file"
    log "[HomeGuard] PID: $!"
    sleep 3
}

# 主逻辑（通过 flock 保证单实例）
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    log "[watchdog] 已有 watchdog 实例运行，退出"
    exit 0
fi

log "=== watchdog 启动 ==="

# 初始化 PID 文件
check_and_start "$LLAMA_PID_FILE" start_llama "llama-server"
check_and_start "$GO2RTC_PID_FILE" start_go2rtc "go2rtc"
check_and_start "$HG_PID_FILE" start_homeguard "HomeGuard"

while true; do
    check_and_start "$LLAMA_PID_FILE" start_llama "llama-server"
    check_and_start "$GO2RTC_PID_FILE" start_go2rtc "go2rtc"
    check_and_start "$HG_PID_FILE" start_homeguard "HomeGuard"
    sleep $INTERVAL
done
