import torch
import time
import logging


class VRAMProtector:
    """显存保护器，防止RTX 3050显存溢出"""

    def __init__(self, max_usage_gb=3.0, buffer_gb=0.8):
        self.buffer_bytes = buffer_gb * (1024**3)  # max_usage_gb 已弃用，用 free_mem 判断
        self.logger = logging.getLogger(__name__)
        self._cuda_available = torch.cuda.is_available()
        if not self._cuda_available:
            self.logger.warning("[显存] CUDA 不可用，将跳过显存检查（使用CPU模式）")

    def check_safe(self):
        """检查显存是否安全"""
        if not self._cuda_available:
            return True, "CUDA 不可用，跳过显存检查"

        free_mem = torch.cuda.mem_get_info()[0]
        total_mem = torch.cuda.mem_get_info()[1]
        used_mem = total_mem - free_mem
        usage_percent = (used_mem / total_mem) * 100

        if free_mem < self.buffer_bytes:
            return False, f"显存不足：空闲 {free_mem/1024**3:.1f}GB/{total_mem/1024**3:.1f}GB, 使用率 {usage_percent:.1f}%"
        return True, f"显存正常：空闲 {free_mem/1024**3:.1f}GB/{total_mem/1024**3:.1f}GB, 使用率 {usage_percent:.1f}%"

    def throttle_if_needed(self, throttle_time=2):
        """如果显存紧张，暂停处理"""
        if not self._cuda_available:
            # CUDA 不可用时不阻塞，让上层使用 CPU
            return True

        is_safe, msg = self.check_safe()
        if not is_safe:
            self.logger.warning(f"[显存] {msg}，暂停AI分析...")
            time.sleep(throttle_time)
            return False
        return True

    def get_vram_stats(self):
        """获取显存统计信息"""
        if self._cuda_available:
            free_mem = torch.cuda.mem_get_info()[0]
            total_mem = torch.cuda.mem_get_info()[1]
            used_mem = total_mem - free_mem
            return {
                'used_gb': used_mem / (1024**3),
                'free_gb': free_mem / (1024**3),
                'total_gb': total_mem / (1024**3),
                'usage_percent': (used_mem / total_mem) * 100
            }
        return None
