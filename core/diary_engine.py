import time
import logging
from collections import Counter, defaultdict
from openai import OpenAI


class DiaryGenerator:
    """日记生成器：根据时间线统计数据调用 llama-server 生成日记"""

    def __init__(self, base_url="http://127.0.0.1:8080/v1",
                 model_name="Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
                 max_tokens=300, temperature=0.3, top_p=0.5):
        self.base_url = base_url
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.logger = logging.getLogger(__name__)
        self.client = OpenAI(base_url=self.base_url, api_key="not-needed", timeout=60)
        self.logger.info(f"日记生成器就绪，接口地址：{self.base_url}")

    def quick_ask(self, prompt, max_tokens=60):
        """快速问答"""
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.3
        )
        return response.choices[0].message.content.strip()

    def generate_daily_report(self, events):
        """生成每日报告：基于检测统计数据，不调用 VL 模型分析图片"""
        if not events:
            return "今日无重要事件记录。"

        try:
            class_counts = Counter(e['class_name'] for e in events)
            zone_objects = defaultdict(Counter)
            for e in events:
                zone = e.get('zone', '其他')
                zone_objects[zone][e['class_name']] += 1

            # 按区域统计
            zone_lines = []
            for zone, objs in zone_objects.items():
                obj_str = "、".join(f"{name}{c}次" for name, c in objs.most_common(5))
                zone_lines.append(f"{zone}：{obj_str}")
            fact_text = "\n".join(zone_lines)

            # 时间范围
            first_ts = time.strftime('%H:%M', time.localtime(events[0]['timestamp']))
            last_ts = time.strftime('%H:%M', time.localtime(events[-1]['timestamp']))

            # 场景推断
            activity = self._infer_activity(class_counts, zone_objects)

            system_prompt = (
                "你是家庭日记助手。根据检测统计数据，写一句简短的家庭日记。\n"
                "规则：\n"
                "1. 只根据数据中提到的内容，绝不编造额外信息\n"
                "2. 用中文，口语化，不超过80字\n"
                "3. 自然流畅，像家人写的日记\n"
                "4. 如果有人出现，提及人物活动；如果没有，只提及检测到的物品"
            )

            user_content = (
                f"检测时段 {first_ts}~{last_ts}\n"
                f"活动统计：\n{fact_text}\n"
                f"场景推断：{activity}\n\n"
                f"请写一句家庭日记："
            )

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                max_tokens=150,
                temperature=0.3,
                top_p=0.5
            )

            diary = response.choices[0].message.content.strip()
            class_summary = "，".join(f"{n}{c}次" for n, c in class_counts.most_common(6))
            return f"📊 {class_summary}\n\n{diary}"

        except Exception as e:
            self.logger.error(f"日记生成出错：{str(e)}")
            return self._fallback_report(events)

    def _infer_activity(self, class_counts, zone_objects):
        """基于规则的场景推断"""
        class_set = set(class_counts.keys())
        has_person = '人' in class_set
        computer = {'笔记本', '键盘', '鼠标'} & class_set
        kitchen = {'微波炉', '烤箱', '冰箱', '水槽'} & class_set
        dining = {'叉子', '刀', '勺子', '餐桌', '蛋糕'} & class_set
        rest = {'椅子', '床'} & class_set
        bedroom = {'床'} & class_set

        parts = []
        if has_person and computer:
            parts.append("主要在电脑前，可能在办公或学习")
        if has_person and kitchen:
            parts.append("在厨房区域有活动")
        if has_person and dining:
            parts.append("用餐区域有活动，可能在吃饭")
        if has_person and rest:
            parts.append("在客厅区域有活动")
        if has_person and bedroom:
            parts.append("在卧室区域有活动")

        # 取最活跃的区域名（兼容 defaultdict(Counter) 和 Counter 两种入参）
        if isinstance(zone_objects, defaultdict):
            zone_totals = {zn: sum(cnt.values()) for zn, cnt in zone_objects.items()}
            top_zones = sorted(zone_totals, key=zone_totals.get, reverse=True)[:3]
            top_zones = [z for z in top_zones if z != '其他']
        else:
            top_zones = [z for z, _ in zone_objects.most_common(3) if z != '其他']
        if top_zones:
            parts.insert(0, f"主要在{'、'.join(top_zones)}活动")

        return "；".join(parts) if parts else "检测到人员活动"

    def _fallback_report(self, events):
        """降级模式：纯规则推断，不调用 LLM"""
        class_counts = Counter(e['class_name'] for e in events)
        zone_counts = Counter(e.get('zone', '其他') for e in events)
        class_set = set(e['class_name'] for e in events)

        first_ts = time.strftime('%H:%M', time.localtime(events[0]['timestamp']))
        last_ts = time.strftime('%H:%M', time.localtime(events[-1]['timestamp']))
        activity = self._infer_activity(class_counts, zone_counts)

        hour_counts = defaultdict(int)
        for e in events:
            hour_counts[time.localtime(e['timestamp']).tm_hour] += 1
        peak_hour = max(hour_counts, key=hour_counts.get) if hour_counts else None
        peak_str = f"，活动高峰在{peak_hour}点左右" if peak_hour else ""

        stats = "，".join(f"{n}{c}次" for n, c in class_counts.most_common(5))
        return (
            f"📊 {stats}\n"
            f"⏰ {first_ts} ~ {last_ts}{peak_str}\n"
            f"💡 {activity}。"
        )
