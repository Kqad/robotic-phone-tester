"""
机械臂批量测试 UI 后端 v4

功能：
1. 多个测试用例逐行输入
2. 单行运行 / 勾选运行 / 全部运行
3. 暂停 / 继续
4. 精简进程输出
5. 每个任务独立 PASS/FAIL、最终截图、详细步骤

使用前提：
- 本文件与 gui_final_no_type.py、lgb.py、timing_tracker.py 放在同一目录
- templates/index.html 放在 templates 目录
- static/style.css 放在 static 目录
"""

import os
import re
import json
import time
import queue
import asyncio
import threading
import traceback
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

import gui_final_no_type as robot_core

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
TEMPLATE_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Robot Arm Batch Test UI")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))


class UserStopException(Exception):
    pass


# =========================
# 状态对象
# =========================
class RuntimeState:
    def __init__(self):
        self.robot = None
        self.detector = None
        self.initialized = False

        self.running = False
        self.paused = False
        self.stop_requested = False
        self.current_case_id = None
        self.current_task = ""
        self.current_debug_dir = None

        self.run_thread = None
        self.log_queue = queue.Queue()

        self.results = {}
        self.case_details = {}
        self.batch_queue = []

        self._last_black_state = None
        self._phone_platform = None
        self._phone_brand = None
        self._phone_guide_started = False
        self._last_step_no = None


STATE = RuntimeState()


# =========================
# 工具函数
# =========================
def now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def safe_name(text: str, max_len: int = 24) -> str:
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9_-]+", "_", text.strip())
    return text[:max_len] or "case"


def push(msg: dict):
    STATE.log_queue.put(msg)


def push_progress(text: str, case_id=None, level="info"):
    push({
        "type": "progress",
        "case_id": case_id or STATE.current_case_id,
        "text": text,
        "level": level,
        "time": now_str(),
    })


def get_debug_dir() -> Path:
    if STATE.current_debug_dir:
        return Path(STATE.current_debug_dir)
    return Path(getattr(robot_core, "debug_dir", "debug_screenshots"))


def list_step_images(debug_dir: Path):
    if not debug_dir or not debug_dir.exists():
        return []
    imgs = sorted([p for p in debug_dir.glob("*.png") if p.is_file()])
    return imgs


def add_step(case_id: str, title: str, observation="", analysis="", decision="", image_path=""):
    detail = STATE.case_details.setdefault(case_id, {"steps": [], "raw_logs": []})
    step_no = len(detail["steps"]) + 1
    item = {
        "index": step_no,
        "title": title or f"第{step_no}步",
        "observation": observation,
        "analysis": analysis,
        "decision": decision,
        "image_path": image_path,
        "time": now_str(),
    }
    detail["steps"].append(item)
    push({"type": "step", "case_id": case_id, "step": item})


def extract_tag(text: str, tag: str) -> str:
    # 支持直到下一个【xxx】或文本结束
    pattern = rf"【{tag}】\s*(.*?)(?=\n\s*【|$)"
    m = re.search(pattern, text, re.S)
    if not m:
        return ""
    val = m.group(1).strip()
    val = re.sub(r"<tool_call>.*?</tool_call>", "", val, flags=re.S).strip()
    return " ".join(val.split())


def parse_model_reply(text: str):
    obs = extract_tag(text, "观察")
    ana = extract_tag(text, "分析")
    dec = extract_tag(text, "决策")
    if obs or ana or dec:
        return obs, ana, dec
    return "", "", ""


def clean_progress_from_stdout(text: str):
    """把原始 print 压缩成 UI 需要的简要进程。"""
    out = []

    # 黑屏检测：只输出结论。兼容“快速排除：非黑屏”和“score=... → 黑屏/非黑屏”两种日志
    if "[黑屏检测]" in text:
        if "非黑屏" in text:
            if STATE._last_black_state != "normal":
                out.append("黑屏检测：正常亮屏，继续")
                STATE._last_black_state = "normal"
            return out
        if "黑屏" in text and "非黑屏" not in text:
            if STATE._last_black_state != "black":
                out.append("黑屏检测：黑屏，准备解锁")
                STATE._last_black_state = "black"
            return out
        return out

    # 原程序每一步的分隔线：--- 第 1/25 步 ---
    m_step = re.search(r"第\s*(\d+)\s*/\s*(\d+)\s*步", text)
    if m_step:
        step_no = int(m_step.group(1))
        STATE._last_step_no = step_no
        out.append(f"Step{step_no}：")
        return out

    # 手机识别
    if "📱 平台:" in text:
        val = text.split("📱 平台:", 1)[-1].strip()
        STATE._phone_platform = val
        return out

    if "📱 品牌:" in text:
        val = text.split("📱 品牌:", 1)[-1].strip()
        STATE._phone_brand = val
        platform = STATE._phone_platform or "unknown"
        out.append(f"检测手机品牌：{val}；系统：{platform}")
        return out

    # 操作指南：文字 bulletpoint
    if "📖 应用抽屉:" in text:
        out.append("操作指南：")
        out.append(f"• 应用抽屉：{text.split('📖 应用抽屉:', 1)[-1].strip()}")
        return out

    if "📖 Spotlight:" in text:
        out.append("操作指南：")
        out.append(f"• Spotlight：{text.split('📖 Spotlight:', 1)[-1].strip()}")
        return out

    if "📖 应用商店:" in text:
        out.append(f"• 应用商店：{text.split('📖 应用商店:', 1)[-1].strip()}")
        return out

    if "📖 特殊注意:" in text:
        out.append(f"• 特殊注意：{text.split('📖 特殊注意:', 1)[-1].strip()}")
        return out

    # 模型回复：只保留 观察/分析/决策
    if "【观察】" in text or "【分析】" in text or "【决策】" in text:
        obs, ana, dec = parse_model_reply(text)
        if obs:
            out.append(f"【观察】{obs}")
        if ana:
            out.append(f"【分析】{ana}")
        if dec:
            out.append(f"【决策】{dec}")

        title = f"第{len(STATE.case_details.get(STATE.current_case_id, {}).get('steps', [])) + 1}步：{dec or '模型决策'}"
        add_step(
            STATE.current_case_id,
            title=title,
            observation=obs,
            analysis=ana,
            decision=dec,
        )
        return out

    # 动作结果保留一行
    if "🎯 动作:" in text:
        out.append(text.strip())
        return out

    if "✅ 任务完成:" in text:
        out.append(text.strip())
        return out

    if "超过" in text and "步" in text:
        out.append(text.strip())
        return out

    if "❌" in text or "⚠️" in text:
        # 过滤掉非常长的 traceback，由 worker 单独处理
        if len(text.strip()) < 300:
            out.append(text.strip())
        return out

    return out


class QueueWriter:
    """把原始程序的 print 转为简要进程，同时保存 raw log。"""
    def __init__(self, q: queue.Queue):
        self.q = q
        self._buf = ""

    def write(self, text):
        if not text:
            return

        # 暂停/结束：当前动作/API不会硬中断，但会在下一次输出节点处理
        if STATE.stop_requested and STATE.running:
            raise UserStopException("用户手动结束当前任务")
        while STATE.paused and STATE.running:
            if STATE.stop_requested:
                raise UserStopException("用户手动结束当前任务")
            time.sleep(0.2)

        self._buf += text
        if "\n" not in self._buf:
            return

        lines = self._buf.splitlines(keepends=False)
        self._buf = "" if text.endswith("\n") else lines.pop() if lines else ""

        for line in lines:
            line = line.rstrip()
            if not line.strip():
                continue

            case_id = STATE.current_case_id
            STATE.case_details.setdefault(case_id, {"steps": [], "raw_logs": []})["raw_logs"].append(line)

            for msg in clean_progress_from_stdout(line):
                push_progress(msg, case_id=case_id)

    def flush(self):
        pass


def describe_final_image(image_path: str) -> str:
    """使用已有 VLM 对最终截图做一句话描述；失败则返回兜底文本。"""
    if not image_path or not Path(image_path).exists():
        return "未获取到最终截图"

    try:
        import base64
        from io import BytesIO
        from PIL import Image

        img = Image.open(image_path)
        buf = BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "请用一句简洁中文描述这张手机截图当前显示的结果，不要超过40个字。"}
            ]
        }]
        resp = robot_core.client.chat.completions.create(
            model=robot_core.MODEL,
            messages=messages,
            temperature=0.1,
        )
        return resp.choices[0].message.content.strip().replace("\n", " ")
    except Exception:
        return "见最终截图"


# =========================
# 机械臂初始化与任务运行
# =========================
def init_robot_once():
    if STATE.initialized:
        detector = STATE.detector
        if detector is not None:
            brand = getattr(detector, "phone_brand", "unknown")
            platform = getattr(detector, "platform", "unknown")
            push_progress(f"检测手机品牌：{brand}；系统：{platform}")
            guide = getattr(detector, "operation_guide", {}) or {}
            if guide:
                push_progress("操作指南：")
                if "open_app_drawer" in guide:
                    push_progress(f"• 应用抽屉：{guide['open_app_drawer'].get('method', '')}")
                if "open_spotlight" in guide:
                    push_progress(f"• Spotlight：{guide['open_spotlight'].get('method', '')}")
                if "open_app_store" in guide:
                    app_store = guide["open_app_store"].get("app_store_name", guide["open_app_store"].get("method", ""))
                    push_progress(f"• 应用商店：{app_store}")
                if "special_notes" in guide:
                    push_progress(f"• 特殊注意：{guide.get('special_notes', '')}")
        return

    robot = robot_core.RobotInterface(robot_core.ROBOT_IP, rotate=robot_core.ROBOT_ROTATE)
    robot.get_status()

    detector = robot_core.smart_init(robot)

    STATE.robot = robot
    STATE.detector = detector
    STATE.initialized = True


def prepare_case(case_id: str, task: str, order: int):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    case_dir = BASE_DIR / "debug_screenshots" / f"{timestamp}_case{order}_{safe_name(task)}"
    case_dir.mkdir(parents=True, exist_ok=True)

    # 关键：让原始程序本次任务的截图写入独立目录
    robot_core.debug_dir = str(case_dir)

    STATE.current_case_id = case_id
    STATE.current_task = task
    STATE.current_debug_dir = str(case_dir)
    STATE._last_black_state = None
    STATE._phone_platform = None
    STATE._phone_brand = None
    STATE._phone_guide_started = False
    STATE._last_step_no = None

    STATE.case_details[case_id] = {
        "case_id": case_id,
        "task": task,
        "order": order,
        "debug_dir": str(case_dir),
        "steps": [],
        "raw_logs": [],
        "images": [],
    }

    push({"type": "case_started", "case_id": case_id, "task": task, "order": order})
    push_progress(f"运行任务{order}：{task}", case_id=case_id, level="case-title")
    push_progress("Step0：初始化", case_id=case_id, level="step-title")


def finish_case(case_id: str, task: str, ok: bool, error: str = ""):
    detail = STATE.case_details.get(case_id, {})
    images = detail.get("images", [])
    final_image = images[-1]["path"] if images else ""
    description = describe_final_image(final_image) if final_image else ("执行失败，未获取到最终截图" if not ok else "未获取到最终截图")

    result = {
        "case_id": case_id,
        "task": task,
        "pf": "PASS" if ok else "FAIL",
        "success": bool(ok),
        "description": description,
        "final_image": final_image,
        "debug_dir": detail.get("debug_dir", ""),
        "steps": detail.get("steps", []),
        "raw_logs": detail.get("raw_logs", []),
        "error": error,
        "finished_at": now_str(),
    }
    STATE.results[case_id] = result
    push({"type": "case_final", "case_id": case_id, "result": result})
    push_progress(f"用例结束：{result['pf']}；{description}", case_id=case_id, level="final")


def run_cases_worker(cases: list, max_steps: int):
    STATE.running = True
    STATE.paused = False
    STATE.stop_requested = False
    STATE.batch_queue = cases

    q_writer = QueueWriter(STATE.log_queue)

    try:
        with redirect_stdout(q_writer), redirect_stderr(q_writer):
            for idx, case in enumerate(cases, start=1):
                while STATE.paused and STATE.running:
                    if STATE.stop_requested:
                        break
                    time.sleep(0.2)

                STATE.stop_requested = False
                case_id = str(case.get("case_id") or f"case_{idx}")
                task = str(case.get("task", "")).strip()
                if not task:
                    continue

                prepare_case(case_id, task, idx)

                try:
                    init_robot_once()
                    ok = robot_core.run_task(
                        STATE.robot,
                        task,
                        detector=STATE.detector,
                        max_steps=max_steps,
                    )
                    if STATE.stop_requested:
                        STATE.stop_requested = False
                        push_progress("用户已结束当前任务，结果记为 FAIL", case_id=case_id, level="error")
                        finish_case(case_id, task, False, error="用户手动结束当前任务")
                    else:
                        finish_case(case_id, task, bool(ok))
                except UserStopException as e:
                    STATE.stop_requested = False
                    push_progress("用户已结束当前任务，结果记为 FAIL", case_id=case_id, level="error")
                    finish_case(case_id, task, False, error=str(e))
                except Exception as e:
                    err = traceback.format_exc()
                    STATE.case_details.setdefault(case_id, {"steps": [], "raw_logs": []})["raw_logs"].append(err)
                    push_progress(f"任务异常：{e}", case_id=case_id, level="error")
                    finish_case(case_id, task, False, error=err)

        push({"type": "batch_done"})

    finally:
        STATE.running = False
        STATE.paused = False
        STATE.stop_requested = False
        STATE.current_case_id = None
        STATE.current_task = ""
        STATE.current_debug_dir = None


# =========================
# API
# =========================
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/api/run_cases")
async def run_cases(payload: dict):
    if STATE.running:
        return {"ok": False, "message": "当前已有任务正在运行"}

    cases = payload.get("cases", [])
    max_steps = int(payload.get("max_steps", 25))

    clean_cases = []
    for i, c in enumerate(cases, start=1):
        task = str(c.get("task", "")).strip()
        if task:
            clean_cases.append({
                "case_id": str(c.get("case_id") or f"case_{int(time.time())}_{i}"),
                "task": task,
            })

    if not clean_cases:
        return {"ok": False, "message": "没有可运行的测试用例"}

    STATE.run_thread = threading.Thread(
        target=run_cases_worker,
        args=(clean_cases, max_steps),
        daemon=True,
    )
    STATE.run_thread.start()

    return {"ok": True, "message": f"已启动 {len(clean_cases)} 个测试用例", "count": len(clean_cases)}


@app.post("/api/pause")
async def pause():
    if not STATE.running:
        return {"ok": False, "message": "当前没有运行中的任务"}
    STATE.paused = True
    push_progress("已暂停：将在当前动作/输出节点后暂停", level="warn")
    return {"ok": True, "message": "已暂停"}


@app.post("/api/resume")
async def resume():
    STATE.paused = False
    push_progress("已继续运行", level="info")
    return {"ok": True, "message": "已继续"}




@app.post("/api/stop_current")
async def stop_current():
    if not STATE.running or not STATE.current_case_id:
        return {"ok": False, "message": "当前没有正在运行的任务"}

    case_id = STATE.current_case_id
    task = STATE.current_task or STATE.case_details.get(case_id, {}).get("task", "")

    STATE.paused = False
    STATE.stop_requested = True

    # 先让前端“测试结果”立刻显示 FAIL；后端在下一个输出节点会正式收尾
    instant_result = {
        "case_id": case_id,
        "task": task,
        "pf": "FAIL",
        "success": False,
        "description": "用户手动结束当前任务，结果记为 FAIL",
        "final_image": "",
        "debug_dir": STATE.case_details.get(case_id, {}).get("debug_dir", ""),
        "steps": STATE.case_details.get(case_id, {}).get("steps", []),
        "raw_logs": STATE.case_details.get(case_id, {}).get("raw_logs", []),
        "error": "用户手动结束当前任务",
        "finished_at": now_str(),
    }
    STATE.results[case_id] = instant_result
    push({"type": "case_final", "case_id": case_id, "result": instant_result})

    push_progress("已请求结束当前任务：测试结果先记为 FAIL，后端将在当前动作/输出节点后收尾", level="error")
    return {"ok": True, "message": "已请求结束当前任务，结果已标记为 FAIL"}

@app.post("/api/reset")
async def reset_robot():
    try:
        if STATE.robot is None:
            STATE.robot = robot_core.RobotInterface(robot_core.ROBOT_IP, rotate=robot_core.ROBOT_ROTATE)
        result = STATE.robot.reset_device()
        return {"ok": True, "message": result}
    except Exception as e:
        return {"ok": False, "message": str(e)}


@app.post("/api/redetect")
async def redetect_phone():
    try:
        if STATE.robot is None:
            STATE.robot = robot_core.RobotInterface(robot_core.ROBOT_IP, rotate=robot_core.ROBOT_ROTATE)
        STATE.detector = robot_core.smart_init(STATE.robot)
        STATE.initialized = True
        return {"ok": True, "message": "重新检测完成"}
    except Exception as e:
        return {"ok": False, "message": str(e)}


@app.get("/api/status")
async def status():
    return {
        "initialized": STATE.initialized,
        "running": STATE.running,
        "paused": STATE.paused,
        "stop_requested": STATE.stop_requested,
        "current_case_id": STATE.current_case_id,
        "current_task": STATE.current_task,
        "debug_dir": str(get_debug_dir()),
        "results": STATE.results,
    }


@app.get("/api/case/{case_id}")
async def case_detail(case_id: str):
    return {
        "ok": True,
        "detail": STATE.case_details.get(case_id, {}),
        "result": STATE.results.get(case_id, {}),
    }


@app.get("/static_img")
async def static_img(path: str):
    p = Path(path).resolve()
    if not p.exists() or p.suffix.lower() not in [".png", ".jpg", ".jpeg"]:
        return JSONResponse({"ok": False, "message": "图片不存在"}, status_code=404)
    return FileResponse(str(p))


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    sent_images = set()

    try:
        while True:
            # 1. 推送队列消息
            while not STATE.log_queue.empty():
                item = STATE.log_queue.get_nowait()
                await websocket.send_json(item)

            # 2. 扫描当前 case 新截图
            case_id = STATE.current_case_id
            debug_dir = get_debug_dir()
            if case_id and debug_dir.exists():
                for img_path in list_step_images(debug_dir):
                    key = f"{case_id}|{img_path}"
                    if key not in sent_images:
                        sent_images.add(key)
                        img_item = {
                            "path": str(img_path),
                            "name": img_path.name,
                            "url": f"/static_img?path={str(img_path)}",
                        }
                        STATE.case_details.setdefault(case_id, {"steps": [], "raw_logs": [], "images": []}).setdefault("images", []).append(img_item)

                        # 自动把最新截图挂到最近一步上
                        steps = STATE.case_details.get(case_id, {}).get("steps", [])
                        if steps:
                            steps[-1]["image_path"] = str(img_path)

                        await websocket.send_json({
                            "type": "image",
                            "case_id": case_id,
                            **img_item,
                        })

            # 3. 推送状态
            await websocket.send_json({
                "type": "status",
                "running": STATE.running,
                "paused": STATE.paused,
                "stop_requested": STATE.stop_requested,
                "initialized": STATE.initialized,
                "current_case_id": STATE.current_case_id,
                "current_task": STATE.current_task,
            })

            await asyncio.sleep(0.6)

    except WebSocketDisconnect:
        pass
