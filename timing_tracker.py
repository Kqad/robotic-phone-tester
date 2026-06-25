
import time
import json
from pathlib import Path
from contextlib import contextmanager
from collections import defaultdict
from datetime import datetime


RUN_REPORT_DIR = Path("timing_reports")
RUN_REPORT_DIR.mkdir(exist_ok=True)

CATEGORY_ORDER = [
    "perception",
    "decision",
    "localization",
    "execution",
    "control",
]

CATEGORY_LABELS_ZH = {
    "perception": "感知时延",
    "decision": "决策时延",
    "localization": "定位时延",
    "execution": "执行时延",
    "control": "流程控制时延",
}

CATEGORY_DESCRIPTIONS_ZH = {
    "perception": "截图、图像预处理、黑屏检测、屏幕状态识别、设备识别",
    "decision": "大模型理解任务与当前界面、生成下一步动作",
    "localization": "点击前二次精定位、局部裁剪放大、坐标换算",
    "execution": "机械臂点击/滑动/复位、设备接口响应",
    "control": "初始化、重试、容错、固定等待、设备扫描",
}

EVENT_DESC_ZH = {
    "scan_devices": "扫描局域网中的可用设备，属于任务前准备。",
    "robot_get_status": "查询机械臂/设备当前状态，确认设备在线可用。",
    "smart_init_total": "任务前初始化总流程，包括截图检查、识别设备与操作指南。",
    "get_transform_image": "从设备获取当前屏幕透视变换后的截图。",
    "load_image_and_encode_base64": "读取截图文件并转成 Base64，供视觉模型使用。",
    "save_step_screenshot": "保存当前步骤截图到调试目录。",
    "wake_double_click_center": "双击屏幕中心尝试唤醒设备。",
    "wake_swipe_unlock": "上滑执行解锁动作。",
    "wake_retry_double_click_center": "黑屏时再次双击屏幕中心唤醒。",
    "wake_retry_swipe_unlock": "黑屏重试时再次上滑解锁。",
    "phone_detector_ask_ai": "调用模型识别设备、状态或操作指南。",
    "main_vl_decision": "主模型根据当前截图理解任务并生成下一步动作。",
    "main_vl_redo_due_to_format": "因输出格式不合规，要求模型重新回答。",
    "crop_and_scale_local_region": "裁剪局部区域并放大，用于二次精定位。",
    "encode_local_region_base64": "将局部放大图转成 Base64，供精定位模型使用。",
    "vl_refine_coordinate": "调用视觉模型对点击位置做二次精定位。",
    "parse_refine_coordinate_reply": "解析精定位模型返回的坐标结果。",
    "save_debug_images": "保存原图和标注图，用于坐标调试。",
    "robot_left_click": "执行单击动作。",
    "robot_double_click": "执行双击动作。",
    "robot_long_press": "执行长按动作。",
    "robot_left_click_drag": "执行拖拽/滑动动作。",
    "voice_input": "执行语音输入：点击麦克风按钮后播放语音内容。",
    "press_keys": "执行按键操作。",
    "force_go_home_after_repeated_actions": "连续重复动作无效后，强制回到桌面。",
    "init_unlock_swipe": "初始化阶段执行解锁滑动。",
    "init_go_home_swipe": "初始化阶段尝试回到桌面。",
}

def describe_event_zh(event: dict) -> str:
    name = event.get("name", "")
    step = event.get("step")
    seconds = event.get("seconds", 0)
    extra = event.get("extra", {}) or {}

    if name in EVENT_DESC_ZH:
        base = EVENT_DESC_ZH[name]
    elif name.startswith("wake_"):
        base = "黑屏唤醒相关动作。"
    elif name.endswith("_sleep"):
        base = "固定等待时间，用于等待界面刷新、动作完成或系统响应。"
    else:
        cat = event.get("category", "")
        base = {
            "perception": "感知链路中的一步，例如截图或图像处理。",
            "decision": "决策链路中的一步，例如模型理解界面并生成动作。",
            "localization": "定位链路中的一步，例如点击前局部精定位。",
            "execution": "执行链路中的一步，例如机械臂动作或设备接口调用。",
            "control": "流程控制链路中的一步，例如等待、重试或保存调试文件。",
        }.get(cat, "流程中的一个步骤。")

    step_text = f"步骤{step}" if step is not None else "该步骤"
    if "text" in extra:
        base += f" 内容为“{extra['text']}”。"
    elif "coord" in extra:
        base += f" 目标坐标为 {extra['coord']}。"
    elif "path" in extra:
        base += f" 文件路径为 {extra['path']}。"

    return f"{step_text}：{CATEGORY_LABELS_ZH.get(event.get('category', ''), '流程时延')}，{base} 花了 {seconds} 秒。"


class TimingTracker:
    def __init__(self, task_name="unknown"):
        self.task_name = self._safe_name(task_name)
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.categories = defaultdict(float)
        self.events = []
        self.meta = {}
        self._run_start = None
        self._run_end = None

    @staticmethod
    def _safe_name(name: str) -> str:
        bad = ['\\', '/', ':', '*', '?', '"', '<', '>', '|']
        for ch in bad:
            name = name.replace(ch, "_")
        return name.strip() or "unknown"

    def start_run(self):
        self._run_start = time.perf_counter()

    def end_run(self):
        self._run_end = time.perf_counter()

    @contextmanager
    def track(self, category, name, step=None, extra=None):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.categories[category] += dt
            self.events.append({
                "step": step,
                "category": category,
                "name": name,
                "seconds": round(dt, 4),
                "extra": extra or {}
            })

    def add_sleep(self, seconds, name="sleep", step=None):
        self.categories["control"] += seconds
        self.events.append({
            "step": step,
            "category": "control",
            "name": name,
            "seconds": round(seconds, 4),
            "extra": {"kind": "explicit_sleep"}
        })

    @property
    def total_seconds(self):
        if self._run_start is None:
            return 0.0
        end = self._run_end if self._run_end is not None else time.perf_counter()
        return end - self._run_start

    def summary(self):
        total = self.total_seconds
        cats = {}
        for k in CATEGORY_ORDER:
            sec = self.categories.get(k, 0.0)
            pct = (sec / total * 100.0) if total > 0 else 0.0
            cats[k] = {
                "label_zh": CATEGORY_LABELS_ZH[k],
                "description_zh": CATEGORY_DESCRIPTIONS_ZH[k],
                "seconds": round(sec, 4),
                "percent": round(pct, 2)
            }

        events = []
        for e in self.events:
            e2 = dict(e)
            e2["note_zh"] = describe_event_zh(e)
            events.append(e2)

        return {
            "run_id": self.run_id,
            "task_name": self.task_name,
            "total_seconds": round(total, 4),
            "meta": self.meta,
            "categories": cats,
            "events": events
        }

    def save(self):
        report = self.summary()
        stage = report.get("meta", {}).get("report_stage")
        prefix = "pre_task" if stage == "pre_task" else "task"
        stem = f"{report['run_id']}_{prefix}_{report['task_name'][:40]}"
        json_path = RUN_REPORT_DIR / f"{stem}.json"
        md_path = RUN_REPORT_DIR / f"{stem}.md"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        lines = []
        lines.append("# 时延报告")
        lines.append("")
        lines.append(f"- run_id: {report['run_id']}")
        lines.append(f"- task: {report['task_name']}")
        if stage == "pre_task":
            lines.append("- report_stage: 任务前报告")
        elif stage == "task":
            lines.append("- report_stage: 任务执行报告")
        lines.append(f"- total_seconds: {report['total_seconds']}")
        lines.append("")
        lines.append(f"总耗时：{report['total_seconds']} 秒。")
        lines.append("")
        lines.append("## 五类占比")
        lines.append("")
        for k in CATEGORY_ORDER:
            v = report["categories"][k]
            lines.append(f"- {k}: {v['seconds']} s ({v['percent']}%)")
            lines.append(f"  - {v['label_zh']}：{v['description_zh']}")
        lines.append("")
        lines.append("## 明细事件（英文原始记录）")
        lines.append("")
        for e in report["events"]:
            lines.append(
                f"- step={e['step']} | {e['category']} | {e['name']} | {e['seconds']} s | {e['extra']}"
            )

        lines.append("")
        lines.append("## 明细事件（中文说明）")
        lines.append("")
        for e in report["events"]:
            lines.append(f"- {e['note_zh']}")

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        print(f"\n📊 时延报告已保存:")
        print(f"   JSON: {json_path}")
        print(f"   MD  : {md_path}")
        return json_path, md_path


def tracked_sleep(seconds, tracker=None, name="sleep", step=None):
    if tracker is not None:
        tracker.add_sleep(seconds, name=name, step=step)
    time.sleep(seconds)
