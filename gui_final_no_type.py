import os
import re
import json
import time
import base64
import numpy as np
import textwrap
from io import BytesIO
from PIL import Image
from openai import OpenAI
from lgb import RobotInterface, scan_devices
import cv2
from PIL import ImageEnhance
from datetime import datetime
from timing_tracker import TimingTracker, tracked_sleep

debug_dir = f"debug_screenshots/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(debug_dir, exist_ok=True)
print("before clear:", os.environ.get("HTTP_PROXY"), os.environ.get("HTTPS_PROXY"))

for k in [
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy"
]:
    os.environ.pop(k, None)

# ========== 配置 ==========
ROBOT_IP = "<your-robot-arm-ip>"
ROBOT_ROTATE = 90
API_KEY = "sk-a525551e8ea74b8a938b62a34a37f285"
MODEL = "gui-plus-2026-02-26"
MODEL_RESOLUTION = 1000

# ★★★ 坐标翻转开关 — 根据你的实际情况调整 ★★★
FLIP_Y = False # 如果机械臂Y轴和屏幕Y轴相反，设True；否则False
FLIP_X = False  # 一般X不需要翻转

client = OpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# ========== System Prompt ==========
SYSTEM_PROMPT = """# Role
You are a phone UI operator controlling a robotic arm to interact with a real phone screen.

# Tool
You have one tool: computer_use.

<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a robotic arm to interact with a phone screen physically. The screen coordinate system is 0-1000 for both x and y.", "parameters": {"type": "object", "required": ["action"], "properties": {
  "action": {"type": "string", "enum": ["left_click", "double_click", "long_press", "left_click_drag", "voice_input", "key", "wait", "terminate", "answer"]},  "coordinate": {"type": "array", "description": "Target point (x,y), required for click actions and drag end point."},
  "start_coordinate": {"type": "array", "description": "Required for left_click_drag."},
  "text": {"type": "string"},
  "keys": {"type": "array"},
  "time": {"type": "number"},
  "status": {"type": "string", "enum": ["success", "failure"]}
}}}}
</tools>

# Tool-call format
Always output tool calls exactly in this form:

<tool_call>
{"name": "computer_use", "arguments": {...}}
</tool_call>

# Hard rules
1. left_click is ONLY for tapping.
2. left_click_drag is ONLY for swipe/scroll/drag.
3. If action is left_click_drag, you MUST provide both start_coordinate and coordinate.
4. If action is left_click / double_click / long_press, you MUST provide coordinate.
5. Do not invent unsupported actions.
6. Do not mix different intentions in one step.
7. 【决策】 and 【操作】 must describe the SAME next step.
8. One turn = one single action only.
# State transition rule
9. If the current screen is inside a wrong app and the target is not visible on this screen, MUST go_home.
10. In that case, first choose a recovery action:
- go_home if the target app could be on the home screen
- look for the right app only after returning to a launcher/home context
11. Never describe an action on a screen that is not currently visible.
12. If the current screen is an app page and your target is a home-screen icon, your next step must be go_home or go_back, not left_click on that icon.
13. If the task requires inputting text by speaking, you may use action "voice_input".
14. For action "voice_input", you MUST provide:
- coordinate: the microphone-like input button to tap first
- text: the sentence to speak
15. Use "voice_input" only when a visible microphone / speech-input / voice-input button is present on the current screen.
16. If the task involves 输入 / 搜索 / 发送消息 / 发送内容 and a visible microphone-like button exists, MUST use "voice_input".
17. Never use action "type".
18. Never use "voice_input" if the microphone button is not currently visible.


# Completion rule
1. If the task has already been completed based on the current screen, you MUST output action "terminate" with status "success".
2. If the task cannot be completed, you MUST output action "terminate" with status "failure".
3. Never only describe that the task is completed in text. You must call terminate.
4. Correct format:
<tool_call>
{"name": "computer_use", "arguments": {"action": "terminate", "status": "success"}}
</tool_call>



# Decision policy
1. First identify the current screen and determine whether it is:
   - home screen / launcher
   - app drawer / app list
   - lock screen
   - inside an app
   - wrong app for the current task
   - target app or target page for the current task

2. Then decide the single best next step based only on the current visible screen.

3. Prefer visible targets over guessing hidden ones.

4. Never click a target that is not currently visible on the screen.

5. Do NOT default to horizontal home-screen swiping unless the screenshot clearly shows that page-switching is necessary.

6. If a device-specific operation guide is provided later in the context, it has higher priority than your general Android or iOS knowledge.

7. If the current screen is inside an app, such as Weather, Music, Settings, Browser, Messages, or any other app page, and the task does not require continuing inside that app, you MUST first return to the home screen.

8. When inside an app page, do NOT directly execute open_app_drawer, open the app drawer, or search for another app.

9. You are allowed to open the app drawer or search for another app ONLY when the current screen is already the home screen, launcher, or app list.

10. If the current screen is a wrong app for the task, the next step must be go_home first. If go_home fails or is unavailable, then try go_back.

11. Do NOT interpret swiping up from the bottom inside an app as opening the app drawer. In an app, this gesture usually performs page scrolling, system navigation, or another app-specific action, not app-drawer opening.

12. Never describe or perform an action on a screen that is not currently visible.

13. If the target app or target button is not visible, choose a safe recovery action first, such as go_home, go_back, wait, or using the device-specific guide.

14. One turn must contain exactly one single action.

# Output format
You MUST always output:

【观察】描述当前屏幕上真实可见的内容，只写你能看到的。
【分析】说明当前状态、目标差距、为什么需要下一步。
【决策】只写一个下一步目标，例如“返回桌面”/“打开应用抽屉”/“点击Chrome”。
【操作】<tool_call>
{"name": "computer_use", "arguments": {...}}
</tool_call>
# Output format end



You MUST include BOTH opening and closing XML tags exactly in the output:
<tool_call>
{"name": "computer_use", "arguments": {...}}
</tool_call>

Do not omit the opening tag.
Do not output raw JSON without <tool_call> tags.
# Consistency examples
- 【操作】 只写与【决策】一致的唯一动作。
- If 【决策】 is “返回桌面”, then 【操作】 must be the home action, not “打开应用抽屉”.
- If 【决策】 is “打开应用抽屉”, then 【操作】 must be the drawer-opening action.
- If 【决策】 is “点击 Chrome”, then action should be left_click, not left_click_drag.

# Consistency example
Wrong:
【观察】当前在音乐App
【决策】重新点击主屏幕上的Camera图标
→ This is invalid, because the home-screen icon is not visible now.

Correct:
【观察】当前在音乐App
【分析】目标“相机”不在当前界面，必须先回到桌面
【决策】返回桌面
【操作】执行回桌面动作
If you cannot determine a reliable target, choose a conservative action such as wait, back, or home based on the provided guide."""

# ========== 黑屏检测 ==========

def is_screen_black(image, debug=True):
    if image is None:
        return True

    if hasattr(image, 'convert'):
        image = np.array(image)
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    p50 = np.percentile(gray, 50)
    p90 = np.percentile(gray, 90)
    mean_val = np.mean(gray)

    if p50 > 25:
        if debug:
            print(f"[黑屏检测] 快速排除: p50={p50:.1f} > 25，非黑屏")
        return False

    brightness_check = (p50 < 15) and (p90 < 50)
    dark_ratio = np.sum(gray < 30) / gray.size
    dark_check = dark_ratio > 0.85
    edges = cv2.Canny(gray, 30, 100)
    edge_ratio = np.sum(edges > 0) / edges.size
    edge_check = edge_ratio < 0.02
    mask = gray < 40
    dark_region_std = np.std(gray[mask]) if np.sum(mask) > 0 else 0
    structure_check = dark_region_std < 10
    super_dark = p50 < 8

    checks = [brightness_check, dark_check, edge_check, structure_check, super_dark]
    score = sum(checks)
    result = score >= 4

    if debug:
        print(f"[黑屏检测] p50={p50:.1f}, p90={p90:.1f}, mean={mean_val:.1f}")
        print(f"  brightness={brightness_check} | dark_ratio={dark_ratio:.2f}({dark_check})")
        print(f"  edge_ratio={edge_ratio:.4f}({edge_check}) | struct_std={dark_region_std:.1f}({structure_check})")
        print(f"  super_dark={super_dark} | score={score}/5 → {'黑屏' if result else '非黑屏'}")

    return result


# ========== 截图 ==========

def get_screenshot_base64(robot: RobotInterface, tracker: TimingTracker = None, step=None):
    if tracker is not None:
        with tracker.track("perception", "get_transform_image", step=step):
            robot.get_transform_image()
    else:
        robot.get_transform_image()

    image_path = f"{ROBOT_IP}.jpg"
    tracked_sleep(0.3, tracker, name="screenshot_settle_sleep", step=step)

    if not os.path.exists(image_path):
        print(f"  ❌ 截图不存在: {image_path}")
        return None, None

    if tracker is not None:
        with tracker.track("perception", "load_image_and_encode_base64", step=step):
            img = Image.open(image_path)
            buffer = BytesIO()
            img.save(buffer, format="PNG")
            b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    else:
        img = Image.open(image_path)
        buffer = BytesIO()
        img.save(buffer, format="PNG")
        b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return b64, img

# ========== 唤醒 ==========


# ========== 统一坐标操作层 ==========
# 所有对机械臂的操作都走这里，不要直接调 robot.move_click / robot.swipe

def robot_click(robot, x, y, click_count=1, hold_time=200):
    # 硬编码：X不翻，Y翻转
    rx = round(1.0 - x, 3)
    ry = round(1.0 - y, 3)

    rx = max(0.0, min(1.0, rx))
    ry = max(0.0, min(1.0, ry))
    print(f"     [robot_click] 屏幕({x:.3f},{y:.3f}) → 机械臂({rx:.3f},{ry:.3f})")

    try:
        result = robot.move_click(rx, ry, click_count=click_count, hold_time=hold_time)
        print(f"     [robot_click_result] {result}")
        return result
    except Exception as e:
        print(f"     [robot_click_error] {type(e).__name__}: {e}")
        return None


def robot_swipe(robot, x1, y1, x2, y2):
    """
    x1,y1 → x2,y2 都是屏幕坐标(0~1)
    屏幕坐标：(0,0)=左上角，(1,1)=右下角
    硬编码：X不翻，Y翻转
    """
    rx1 = round(1.0 - x1, 3)
    ry1 = round(1.0 - y1, 3)
    rx2 = round(1.0 - x2, 3)
    ry2 = round(1.0 - y2, 3)

    rx1, ry1 = max(0.0, min(1.0, rx1)), max(0.0, min(1.0, ry1))
    rx2, ry2 = max(0.0, min(1.0, rx2)), max(0.0, min(1.0, ry2))

    print(f"     [robot_swipe] 屏幕({x1:.3f},{y1:.3f})→({x2:.3f},{y2:.3f}) | 机械臂({rx1:.3f},{ry1:.3f})→({rx2:.3f},{ry2:.3f})")

    try:
        result = robot.swipe(rx1, ry1, rx2, ry2)
        print(f"     [robot_swipe_result] {result}")
        return result
    except Exception as e:
        print(f"     [robot_swipe_error] {type(e).__name__}: {e}")
        return None


def model_to_screen(x_model, y_model):
    """模型坐标(0-1000) → 屏幕坐标(0-1)"""
    x = max(0.0, min(1.0, x_model / MODEL_RESOLUTION))
    y = max(0.0, min(1.0, y_model / MODEL_RESOLUTION))
    return x, y


def to_robot_coord(x_model, y_model):
    """
    模型坐标(0-1000) → 机器人坐标(0-1)
    硬编码：X不翻，Y翻转
    """
    x = max(0.0, min(1.0, x_model / MODEL_RESOLUTION))
    y = max(0.0, min(1.0, y_model / MODEL_RESOLUTION))

    rx = x
    ry = 1.0 - y

    return rx, ry


# ========== 唤醒 ==========
def wake_up_phone(robot: RobotInterface, tracker: TimingTracker = None, step=None):
    print("  📱 黑屏唤醒...")
    # 双击屏幕中心唤醒
    if tracker is not None:
        with tracker.track("execution", "wake_double_click_center", step=step):
            robot_click(robot, 0.5, 0.5, click_count=2, hold_time=200)
    else:
        robot_click(robot, 0.5, 0.5, click_count=2, hold_time=200)
    tracked_sleep(1.5, tracker, name="wake_after_double_click_sleep", step=step)

    # 从下往上滑解锁（屏幕坐标：y=0.8是下方，y=0.2是上方）
    if tracker is not None:
        with tracker.track("execution", "wake_swipe_unlock", step=step):
            robot_swipe(robot, 0.5, 1, 0.5, 0.05)
    else:
        robot_swipe(robot, 0.5, 1, 0.5, 0.05)
    tracked_sleep(2, tracker, name="wake_after_swipe_sleep", step=step)

    _, check_img = get_screenshot_base64(robot, tracker=tracker, step=step)
    if is_screen_black(check_img):
        print("  ⚠️ 仍黑屏，再试...")
        if tracker is not None:
            with tracker.track("execution", "wake_retry_double_click_center", step=step):
                robot_click(robot, 0.5, 0.5, click_count=2, hold_time=200)
        else:
            robot_click(robot, 0.5, 0.5, click_count=2, hold_time=200)
        tracked_sleep(1.5, tracker, name="wake_retry_after_double_click_sleep", step=step)
        if tracker is not None:
            with tracker.track("execution", "wake_retry_swipe_unlock", step=step):
                robot_swipe(robot, 0.5, 1, 0.5, 0.05)
        else:
            robot_swipe(robot, 0.5, 1, 0.5, 0.05)
        tracked_sleep(2, tracker, name="wake_retry_after_swipe_sleep", step=step)

def calibrate_coordinates(robot: RobotInterface):
    test_points = [
        ("左上角", 0.1, 0.1),
        ("右上角", 0.9, 0.1),
        ("中心",   0.5, 0.5),
        ("左下角", 0.1, 0.9),
        ("右下角", 0.9, 0.9),
    ]
    for name, sx, sy in test_points:
        print(f"  即将点击屏幕【{name}】: 屏幕坐标({sx},{sy})")
        input("  按回车执行...")
        robot_click(robot, sx, sy, click_count=1, hold_time=300)
        time.sleep(1)

        result = input(f"  机械臂点到了屏幕的{name}吗？(y/n): ").strip().lower()
        if result != 'y':
            print(f"  ❌ 坐标映射不正确！请调整 FLIP_X / FLIP_Y 设置")
            print(f"     当前: FLIP_X={FLIP_X}, FLIP_Y={FLIP_Y}")
            print(f"     建议: 如果X方向反了设FLIP_X=True/False，Y方向反了设FLIP_Y=True/False")
            return False

    print("\n  ✅ 所有校准点通过！坐标映射正确。")
    return True


# ========== 解析模型输出（含矛盾修正） ==========

def parse_response(response_text: str) -> dict:
    """
    解析模型输出中的 tool_call，并做必要的容错修正。

    支持以下几类异常格式：
    1. 标准格式：
       <tool_call>
       {"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 911]}}
       </tool_call>

    2. 缺少 <tool_call> 标签，但正文中有 computer_use JSON

    3. 模型错误输出：
       {"name": "left_click", "coordinate": [500, 911]}

    4. JSON 末尾多了一个或多个右大括号：
       {"name": "left_click", "coordinate": [500, 911]}}
    """

    # =========================================================
    # 0. 从回复中提取 JSON 字符串
    # =========================================================
    json_text = None

    # 标准 tool_call 包裹
    match = re.search(
        r'<tool_call>\s*(\{.*?\})\s*</tool_call>',
        response_text,
        re.DOTALL
    )

    if match:
        json_text = match.group(1).strip()
    else:
        # 兜底1：只有 JSON + </tool_call>，但缺少开头 <tool_call>
        fallback = re.search(
            r'(\{.*?\})\s*</tool_call>',
            response_text,
            re.DOTALL
        )
        if fallback:
            print("  ⚠️ 未找到完整 <tool_call> 包裹，使用 fallback JSON 解析")
            json_text = fallback.group(1).strip()
        else:
            # 兜底2：直接从全文中寻找第一个 JSON 对象
            start = response_text.find("{")
            if start >= 0:
                brace = 0
                end = -1

                for i, ch in enumerate(response_text[start:], start=start):
                    if ch == "{":
                        brace += 1
                    elif ch == "}":
                        brace -= 1
                        if brace == 0:
                            end = i + 1
                            break

                if end > start:
                    print("  ⚠️ 未找到 <tool_call> 标签，直接从回复中提取 JSON")
                    json_text = response_text[start:end].strip()

    if not json_text:
        complete_keywords = [
            "任务已完成",
            "任务已满足",
            "已完成任务",
            "已经完成",
            "已成功",
            "成功查询",
            "已经成功查询",
            "无需进一步操作",
            "无需额外操作",
            "当前界面已经",
            "说明用户已经成功",
            "任务“",
            "任务\""
        ]

        failure_keywords = [
            "无法完成",
            "不能完成",
            "任务失败",
            "未能完成",
            "出错",
            "异常",
            "无法继续"
        ]

        if any(k in response_text for k in failure_keywords):
            print("  ⚠️ 未找到 tool_call，但文本判断任务失败，自动 terminate failure")
            return {
                "name": "computer_use",
                "arguments": {
                    "action": "terminate",
                    "status": "failure"
                }
            }

        if any(k in response_text for k in complete_keywords):
            print("  ✅ 未找到 tool_call，但文本判断任务已完成，自动 terminate success")
            return {
                "name": "computer_use",
                "arguments": {
                    "action": "terminate",
                    "status": "success"
                }
            }

        print("  ❌ 未找到 <tool_call> 或可解析 JSON")
        return None

    # =========================================================
    # 1. JSON 解析 + 容错修复
    # =========================================================
    tool_call = None

    try:
        tool_call = json.loads(json_text)
    except json.JSONDecodeError as e:
        print(f"  ⚠️ JSON 直接解析失败: {e}")

        # 容错1：末尾多余右大括号
        fixed_text = json_text.strip()
        while fixed_text.endswith("}") and fixed_text.count("{") < fixed_text.count("}"):
            fixed_text = fixed_text[:-1].strip()

        try:
            tool_call = json.loads(fixed_text)
            print("  ✅ 已自动修复多余右括号")
        except Exception:
            # 容错2：从 json_text 中提取第一个完整 JSON 对象
            try:
                start = json_text.find("{")
                brace = 0
                end = -1

                for i, ch in enumerate(json_text[start:], start=start):
                    if ch == "{":
                        brace += 1
                    elif ch == "}":
                        brace -= 1
                        if brace == 0:
                            end = i + 1
                            break

                if start >= 0 and end > start:
                    candidate = json_text[start:end]
                    tool_call = json.loads(candidate)
                    print("  ✅ 已提取首个完整 JSON 对象")
                else:
                    raise ValueError("未找到完整 JSON 对象")
            except Exception as e2:
                print(f"  ❌ JSON 修复失败: {e2}")
                return None

    if not isinstance(tool_call, dict):
        print("  ❌ tool_call 不是 dict")
        return None

    # =========================================================
    # 2. 修正模型把 action 错写到 name 的情况
    # =========================================================
    valid_actions = {
        "left_click", "double_click", "long_press",
        "left_click_drag", "voice_input", "key",
        "wait", "terminate", "answer", "type"
    }

    # 错误格式：
    # {"name": "left_click", "coordinate": [500, 911]}
    if tool_call.get("name") in valid_actions and "arguments" not in tool_call:
        wrong_action = tool_call.get("name")
        print(f"  ⚠️ tool_call 格式纠偏: name='{wrong_action}' → arguments.action")

        new_args = {"action": wrong_action}

        for k in [
            "coordinate",
            "start_coordinate",
            "text",
            "keys",
            "time",
            "status"
        ]:
            if k in tool_call:
                new_args[k] = tool_call[k]

        tool_call = {
            "name": "computer_use",
            "arguments": new_args
        }

    # 另一种错误格式：
    # {"action": "left_click", "coordinate": [500, 911]}
    if "action" in tool_call and "arguments" not in tool_call:
        wrong_action = tool_call.get("action")
        print("  ⚠️ tool_call 缺少 name/arguments，自动包装为 computer_use")

        new_args = {"action": wrong_action}

        for k in [
            "coordinate",
            "start_coordinate",
            "text",
            "keys",
            "time",
            "status"
        ]:
            if k in tool_call:
                new_args[k] = tool_call[k]

        tool_call = {
            "name": "computer_use",
            "arguments": new_args
        }

    # name 不对但 arguments 存在时，也强制修正
    if tool_call.get("name") != "computer_use" and "arguments" in tool_call:
        print(f"  ⚠️ tool_call name='{tool_call.get('name')}'，自动修正为 computer_use")
        tool_call["name"] = "computer_use"

    args = tool_call.get("arguments", {})
    if not isinstance(args, dict):
        print("  ❌ arguments 不是 dict")
        return None

    action = args.get("action", "")

    if not action:
        print("  ❌ arguments 缺少 action")
        return None

    # =========================================================
    # 3. 提取【决策】和【操作】，用于语义纠偏
    # =========================================================
    decision_match = re.search(r'【决策】\s*(.+)', response_text)
    op_match = re.search(r'【操作】\s*(.+)', response_text)

    decision_text = decision_match.group(1).strip() if decision_match else ""
    action_desc = op_match.group(1).strip() if op_match else ""

    merged_text = f"{decision_text} {action_desc}"
    desc_lower = merged_text.lower()

    # =========================================================
    # 4. 滑动类纠偏
    # =========================================================
    swipe_keywords = [
        "向左滑", "向右滑", "向上滑", "向下滑",
        "左滑", "右滑", "上滑", "下滑",
        "滑到", "滑动到", "滚动",
        "scroll", "swipe", "drag", "翻页"
    ]

    wants_swipe = any(kw in desc_lower for kw in swipe_keywords)

    if wants_swipe and action != "left_click_drag":
        print(f"  ⚠️ 矛盾修正: 操作中要求滑动但动作='{action}' → left_click_drag")

        if any(kw in desc_lower for kw in ["向右", "右滑", "right"]):
            start, end = [200, 500], [800, 500]
        elif any(kw in desc_lower for kw in ["向左", "左滑", "left", "翻页"]):
            start, end = [800, 500], [200, 500]
        elif any(kw in desc_lower for kw in ["向上", "上滑", "up", "滚动"]):
            start, end = [500, 1000], [500, 200]
        elif any(kw in desc_lower for kw in ["向下", "下滑", "down"]):
            start, end = [500, 0], [500, 700]
        else:
            start, end = [500, 850], [500, 250]

        tool_call["arguments"] = {
            "action": "left_click_drag",
            "start_coordinate": start,
            "coordinate": end
        }
        return tool_call

    # =========================================================
    # 5. 语音输入纠偏
    # =========================================================
    voice_keywords = [
        "语音输入",
        "点击麦克风按钮并输入",
        "点击麦克风并输入",
        "使用语音输入",
        "通过语音输入",
        "说出",
        "播报"
    ]

    wants_voice = any(kw in merged_text for kw in voice_keywords)

    if wants_voice and action == "left_click":
        coord = args.get("coordinate")

        if coord and len(coord) == 2:
            quoted = re.findall(r'[“"](.*?)[”"]', merged_text)
            voice_text = quoted[-1].strip() if quoted else ""

            if voice_text:
                print("  ⚠️ 检测到语音输入描述，但 tool_call 仅为 left_click，自动改为 voice_input")
                tool_call["arguments"] = {
                    "action": "voice_input",
                    "coordinate": coord,
                    "text": voice_text
                }
                return tool_call

            print("  ⚠️ 检测到语音输入意图，但未提取到要说的话")
            return None

    # =========================================================
    # 6. 禁用 type，尽量转成 voice_input
    # =========================================================
    if action == "type":
        text_value = args.get("text", "").strip()
        coord = args.get("coordinate")

        if coord and len(coord) == 2 and text_value:
            print("  ⚠️ 检测到 type，自动改为 voice_input")
            tool_call["arguments"] = {
                "action": "voice_input",
                "coordinate": coord,
                "text": text_value
            }
            return tool_call

        print("  ⚠️ 当前系统已禁用 type，且缺少可转为 voice_input 的完整参数")
        return None

    # =========================================================
    # 7. 参数完整性校验
    # =========================================================
    args = tool_call.get("arguments", {})
    action = args.get("action", "")

    if action == "voice_input":
        coord = args.get("coordinate")
        text = args.get("text", "").strip()

        if not coord or len(coord) != 2:
            print("  ❌ voice_input 缺少 coordinate（麦克风按钮坐标）")
            return None

        if not text:
            print("  ❌ voice_input 缺少 text（要说的话）")
            return None

    elif action in ("left_click", "double_click", "long_press"):
        coord = args.get("coordinate")

        if not coord or len(coord) != 2:
            print(f"  ❌ {action} 缺少 coordinate")
            return None

    elif action == "left_click_drag":
        start = args.get("start_coordinate")
        end = args.get("coordinate")

        if not start or len(start) != 2 or not end or len(end) != 2:
            print("  ❌ left_click_drag 缺少 start_coordinate 或 coordinate")
            return None

    elif action == "key":
        keys = args.get("keys")

        if not keys or not isinstance(keys, list):
            print("  ❌ key 缺少 keys")
            return None

    elif action == "wait":
        if "time" not in args:
            args["time"] = 2
            tool_call["arguments"] = args

    elif action == "terminate":
    # 如果模型终止任务但没写 status，根据文本语义自动补 success / failure
        status = args.get("status", "").strip()

        if not status:
            success_keywords = [
                "任务已完成", "已完成", "成功", "完成任务",
                "任务“", "任务\"", "已成功", "可以终止",
                "终止任务"
            ]
            failure_keywords = [
                "失败", "无法完成", "不能完成", "未完成",
                "出错", "异常", "无法继续"
            ]

            merged_all = response_text

            if any(k in merged_all for k in failure_keywords):
                args["status"] = "failure"
            elif any(k in merged_all for k in success_keywords):
                args["status"] = "success"
            else:
                args["status"] = "success"  # terminate 默认按完成处理

            tool_call["arguments"] = args
            print(f"  ✅ terminate 未提供 status，自动补为: {args['status']}")

    elif action == "answer":
        pass

    else:
        print(f"  ❌ 不支持的 action: {action}")
        return None

    return tool_call


# ========== execute_action 也改 ==========
def execute_action(robot: RobotInterface, args: dict, tracker: TimingTracker = None, step=None) -> str:
    action = args.get("action")
    print(f"  🎯 动作: {action}")

    if action == "left_click":
        x_m, y_m = args["coordinate"]
        x, y = model_to_screen(x_m, y_m)
        if tracker is not None:
            with tracker.track("execution", "robot_left_click", step=step, extra={"coord": [x_m, y_m]}):
                robot_click(robot, x, y, click_count=1, hold_time=200)
        else:
            robot_click(robot, x, y, click_count=1, hold_time=200)

    elif action == "double_click":
        x_m, y_m = args["coordinate"]
        x, y = model_to_screen(x_m, y_m)
        if tracker is not None:
            with tracker.track("execution", "robot_double_click", step=step, extra={"coord": [x_m, y_m]}):
                robot_click(robot, x, y, click_count=2, hold_time=200)
        else:
            robot_click(robot, x, y, click_count=2, hold_time=200)

    elif action == "long_press":
        x_m, y_m = args["coordinate"]
        x, y = model_to_screen(x_m, y_m)
        if tracker is not None:
            with tracker.track("execution", "robot_long_press", step=step, extra={"coord": [x_m, y_m]}):
                robot_click(robot, x, y, click_count=1, hold_time=1000)
        else:
            robot_click(robot, x, y, click_count=1, hold_time=1000)

    elif action == "left_click_drag":
        sx_m, sy_m = args.get("start_coordinate", [500, 500])
        ex_m, ey_m = args.get("coordinate", [500, 500])
        sx, sy = model_to_screen(sx_m, sy_m)
        ex, ey = model_to_screen(ex_m, ey_m)
        if tracker is not None:
            with tracker.track("execution", "robot_left_click_drag", step=step, extra={"start": [sx_m, sy_m], "end": [ex_m, ey_m]}):
                robot_swipe(robot, sx, sy, ex, ey)
        else:
            robot_swipe(robot, sx, sy, ex, ey)


    elif action == "voice_input":
        text = args.get("text", "").strip()
        coord = args.get("coordinate")
        if not coord or len(coord) != 2 or not text:
            print("  ❌ voice_input 参数不完整，需要 coordinate + text")
            return "CONTINUE"

        x_m, y_m = coord
        x, y = model_to_screen(x_m, y_m)

        print(f"     语音输入: {text}")
        print(f"     麦克风坐标: {coord}")

        if tracker is not None:
            with tracker.track("execution", "voice_input", step=step, extra={"text": text, "coord": coord}):
                # 1. 先点击麦克风按钮
                robot_click(robot, x, y, click_count=1, hold_time=200)

                # 2. 等待语音输入就绪
                tracked_sleep(0.3, tracker, name="after_mic_click_before_tts", step=step)

                # 3. 播放语音
                robot.play_audio(text, wait=False)

                # 4. 等待系统处理语音输入
                tracked_sleep(2.0, tracker, name="after_voice_input_tts", step=step)
        else:
            robot_click(robot, x, y, click_count=1, hold_time=200)
            time.sleep(0.8)
            robot.play_audio(text, wait=False)
            time.sleep(2.0)

    elif action == "key":
        keys = args.get("keys", [])
        print(f"     按键: {keys}")
        if tracker is not None:
            with tracker.track("execution", "press_keys", step=step, extra={"keys": keys}):
                import subprocess
                key_map = {"back": "KEYCODE_BACK", "enter": "KEYCODE_ENTER", "home": "KEYCODE_HOME"}
                for k in keys:
                    code = key_map.get(k, f"KEYCODE_{k.upper()}")
                    subprocess.run(["adb", "shell", "input", "keyevent", code])
        else:
            import subprocess
            key_map = {"back": "KEYCODE_BACK", "enter": "KEYCODE_ENTER", "home": "KEYCODE_HOME"}
            for k in keys:
                code = key_map.get(k, f"KEYCODE_{k.upper()}")
                subprocess.run(["adb", "shell", "input", "keyevent", code])

    elif action == "wait":
        t = args.get("time", 2)
        print(f"     等待 {t}s")
        tracked_sleep(t, tracker, name="model_wait_action", step=step)

    elif action == "terminate":
        status = args.get("status", "success")
        print(f"  ✅ 任务完成: {status}")
        return "DONE"

    elif action == "answer":
        print(f"  💬 {args.get('text', '')}")
        return "DONE"

    return "CONTINUE"

# ============================================================
# 智能手机检测模块
# ============================================================

class PhoneDetector:
    def __init__(self, robot: RobotInterface, tracker: TimingTracker = None):
        self.robot = robot
        self.tracker = tracker
        self.platform = None
        self.phone_brand = None
        self.phone_model = None
        self.os_version = None
        self.nav_mode = None
        self.operation_guide = {}

    def _ask_ai(self, screenshot_b64: str, question: str) -> dict:
        messages = [
            {
                "role": "system",
                "content": (
                    "你是手机识别专家。根据手机屏幕截图回答问题。"
                    "务必用JSON格式回复，不要有其他内容。"
                )
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{screenshot_b64}"}},
                    {"type": "text", "text": question}
                ]
            }
        ]

        try:
            if self.tracker is not None:
                with self.tracker.track("decision", "phone_detector_ask_ai"):
                    resp = client.chat.completions.create(
                        model=MODEL,
                        messages=messages,
                        temperature=0.1,
                    )
            else:
                resp = client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    temperature=0.1,
                )
            text = resp.choices[0].message.content.strip()
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return {"raw": text}
        except Exception as e:
            print(f"  ❌ AI请求失败: {e}")
            return {}
    def detect_phone_model(self, screenshot_b64: str) -> dict:
        print("\n🔍 识别手机型号...")
        question = """请分析这张手机截图，识别设备平台、品牌和型号。

    判断依据：
    - 该品牌特有的APP图标样式和名称

    - 系统UI风格（圆角、配色、字体）

    - 桌面/启动器风格
    

    请用JSON回复：
    {
        "platform": "iOS / Android / unknown",
        "brand": "Apple / Google / Samsung / Xiaomi / Huawei / OPPO / vivo / OnePlus / unknown",

        "confidence": "high / medium / low",
        "clues": "你的判断依据，看到了什么该品牌或系统特有的图标和ui设计"
    }"""

        result = self._ask_ai(screenshot_b64, question)

        self.platform = result.get("platform", "unknown")
        self.phone_brand = result.get("brand", "unknown")
        self.phone_model = result.get("model", "unknown")
        self.os_version = result.get("os_version", "unknown")
        self.nav_mode = result.get("nav_mode", "unknown")

        print(f"  📱 平台: {self.platform}")
        print(f"  📱 品牌: {self.phone_brand}")

        print(f"  📱 置信度: {result.get('confidence', '?')}")
        print(f"  📱 依据: {result.get('clues', '?')}")
        return result



    def detect_screen_state(self, screenshot_b64: str) -> dict:
        print("\n🔍 检测屏幕状态...")
        question = """请分析这张手机截图，判断当前屏幕状态。

    请用JSON回复：
    {
        "state": "lock_screen / home_screen / home_screen_folder / app_library / app_drawer / app_running / notification_panel / control_center / settings / other",
        "details": "具体描述",
        "visible_apps": ["能看到的应用图标名称列表"],
        "has_search_bar": true,
        "has_dock": true,
        "page_indicator_dots": 0,
        "is_ios_style": true,
        "is_android_style": false
    }"""

        result = self._ask_ai(screenshot_b64, question)
        state = result.get("state", "unknown")
        print(f"  📺 状态: {state}")
        print(f"  📺 详情: {result.get('details', '?')}")
        print(f"  📺 可见App: {result.get('visible_apps', [])}")
        return result


    def get_operation_guide(self, screenshot_b64: str) -> dict:
        print("\n🧠 获取操作指南...")

        platform = getattr(self, "platform", "unknown")
        nav_mode = self.nav_mode or "unknown"
        os_version = getattr(self, "os_version", "unknown")

        if platform == "iOS" or self.phone_brand == "Apple" or nav_mode == "ios_gesture":
            question = f"""这是一台 Apple {self.phone_model}，系统为 iOS，版本约 {os_version}。

    请告诉我这台 iPhone 的具体操作方式。使用 0-1000 坐标系（屏幕左上角是0,0，右下角是1000,1000）。

    请用JSON回复：
    {{
        "go_home": {{
            "method": "回到主屏幕",
            "action": "left_click_drag",
            "start_coordinate": [500, 1000],
            "coordinate": [500, 200]
        }},
        "go_back": {{
            "method": "返回上一页（如果当前App支持侧滑返回）",
            "action": "left_click_drag",
            "start_coordinate": [950, 500],
            "coordinate": [250, 500]
        }},
        "swipe_home_left": {{
            "method": "主屏向左翻页（看右边页面）",
            "action": "left_click_drag",
            "start_coordinate": [850, 500],
            "coordinate": [150, 500]
        }},
        "swipe_home_right": {{
            "method": "主屏向右翻页（看左边页面）",
            "action": "left_click_drag",
            "start_coordinate": [150, 500],
            "coordinate": [850, 500]
        }},
        "open_spotlight": {{
            "method": "从主屏中部向下轻拉打开Spotlight搜索",
            "action": "left_click_drag",
            "start_coordinate": [500, 250],
            "coordinate": [500, 650]
        }},
        "open_app_library": {{
            "method": "在主屏最右一页继续左滑进入App Store",
            "action": "left_click_drag",
            "start_coordinate": [850, 500],
            "coordinate": [150, 500]
        }},
        "open_app_store": {{
            "method": "打开 App Store",
            "app_store_name": "App Store",
            "steps": "点击主屏或Dock中的App Store图标"
        }},
        "scroll_up": {{
            "method": "页面内容向上滚动（手指向上滑）",
            "action": "left_click_drag",
            "start_coordinate": [500, 850],
            "coordinate": [500, 250]
        }},
        "scroll_down": {{
            "method": "页面内容向下滚动（手指向下滑）",
            "action": "left_click_drag",
            "start_coordinate": [500, 250],
            "coordinate": [500, 850]
        }},
        "special_notes": "iPhone没有Android式应用抽屉。不要把从底部上滑解释为打开应用抽屉或者打开App Store；底部上滑通常更接近回主屏或多任务。若主屏未见目标App，优先考虑主屏翻页、App Store或Spotlight搜索。"
    }}"""
        else:
                    question = f"""这是一台 {self.phone_brand} {self.phone_model} 手机，
            系统为 Android，版本约 {os_version}，导航模式为 {nav_mode}。

            请告诉我这台 Android 手机的具体操作方式。用 0-1000 坐标系。

            请用JSON回复：
            {{
                "open_app_drawer": {{
                    "method": "具体怎么做",
                    "action": "left_click_drag",
                    "start_coordinate": [500, 850],
                    "coordinate": [500, 400],
                    "notes": "从屏幕下部开始，长距离上滑到屏幕上方"
                }},
                "swipe_home_left": {{
                    "method": "桌面向左翻页",
                    "action": "left_click_drag",
                    "start_coordinate": [900, 500],
                    "coordinate": [100, 500]
                }},
                "swipe_home_right": {{
                    "method": "桌面向右翻页",
                    "action": "left_click_drag",
                    "start_coordinate": [100, 500],
                    "coordinate": [900, 500]
                }},
                "open_app_store": {{
                    "method": "怎么打开应用商店",
                    "app_store_name": "Google Play / 华为应用市场 / 小米应用商店 / 其他",
                    "steps": "具体步骤"
                }},
                "go_home": {{
                    "method": "回到桌面",
                    "action": "left_click_drag",
                    "start_coordinate": [500, 1000],
                    "coordinate": [500, 800],
                    "notes": "从屏幕最底部边缘短距离上滑"
                }},
                "go_back": {{
                    "method": "返回上一页",
                    "action": "left_click_drag",
                    "start_coordinate": [980, 500],
                    "coordinate": [300, 500]
                }},
                "scroll_up": {{
                    "method": "页面内容向上滚动（手指向上滑）",
                    "action": "left_click_drag",
                    "start_coordinate": [500, 850],
                    "coordinate": [500, 200],
                    "notes": "在页面内容区域滑动，避开底部导航栏"
                }},
                "scroll_down": {{
                    "method": "页面内容向下滚动（手指向下滑）",
                    "action": "left_click_drag",
                    "start_coordinate": [500, 200],
                    "coordinate": [500, 800],
                    "notes": "在页面内容区域滑动，避开顶部状态栏"
                }},
                "special_notes": "特殊操作习惯"
            }}"""

        result = self._ask_ai(screenshot_b64, question)
        self.operation_guide = result

        if platform == "iOS" or self.phone_brand == "Apple" or nav_mode == "ios_gesture":
            print(f"  📖 Spotlight: {result.get('open_spotlight', {}).get('method', '?')}")
            # print(f"  📖 App Store: {result.get('open_app_library', {}).get('method', '?')}")
            print(f"  📖 应用商店: {result.get('open_app_store', {}).get('app_store_name', '?')}")
        else:
            print(f"  📖 应用抽屉: {result.get('open_app_drawer', {}).get('method', '?')}")
            print(f"  📖 应用商店: {result.get('open_app_store', {}).get('app_store_name', '?')}")

        print(f"  📖 特殊注意: {result.get('special_notes', '无')}")
        return result


    def execute_guide_action(self, action_name: str):
        if action_name not in self.operation_guide:
            print(f"  ❌ 操作指南中没有 '{action_name}'")
            return False

        guide = self.operation_guide[action_name]
        action_type = guide.get("action", "")

        if action_type == "left_click_drag":
            start = guide.get("start_coordinate", [500, 800])
            end = guide.get("coordinate", [500, 200])
            sx, sy = model_to_screen(start[0], start[1])
            ex, ey = model_to_screen(end[0], end[1])
            robot_swipe(self.robot, sx, sy, ex, ey)
            return True

        elif action_type == "left_click":
            coord = guide.get("coordinate", [500, 500])
            x, y = model_to_screen(coord[0], coord[1])
            robot_click(self.robot, x, y)
            return True

        else:
            print(f"  ⚠️ 未知动作类型: {action_type}")
            return False


# ============================================================
# 智能初始化
# ============================================================

def _smart_init_impl(robot: RobotInterface, tracker: TimingTracker = None) -> PhoneDetector:
    detector = PhoneDetector(robot, tracker=tracker)

    print("\n" + "=" * 60)
    print("🚀 智能初始化")
    print("=" * 60)

    print("\n--- Step 1: 截图检查 ---")
    screenshot_b64, raw_img = get_screenshot_base64(robot, tracker=tracker, step="init")

    if screenshot_b64 is None:
        print("  ❌ 无法截图")
        return detector

    if is_screen_black(raw_img):
        wake_up_phone(robot, tracker=tracker, step="init")
        tracked_sleep(1, tracker, name="init_after_wake_sleep", step="init")
        screenshot_b64, raw_img = get_screenshot_base64(robot, tracker=tracker, step="init")
        if screenshot_b64 is None or is_screen_black(raw_img):
            print("  ❌ 唤醒失败")
            return detector

    print("\n--- Step 2: 识别手机型号 ---")
    model_info = detector.detect_phone_model(screenshot_b64)

    print("\n--- Step 3: 检测屏幕状态 ---")
    state_info = detector.detect_screen_state(screenshot_b64)
    current_state = state_info.get("state", "unknown")

    if current_state == "lock_screen":
        print("  🔓 在锁屏，尝试解锁...")
        if tracker is not None:
            with tracker.track("execution", "init_unlock_swipe", step="init"):
                robot_swipe(robot, 0.5, 0.99, 0.5, 0.2)
        else:
            robot_swipe(robot, 0.5, 0.99, 0.5, 0.2)
        tracked_sleep(2, tracker, name="init_after_unlock_sleep", step="init")
        screenshot_b64, _ = get_screenshot_base64(robot, tracker=tracker, step="init")
        if screenshot_b64:
            state_info = detector.detect_screen_state(screenshot_b64)
            current_state = state_info.get("state", "unknown")

    if current_state != "home_screen":
        print(f"  ⚠️ 当前不在桌面，尝试回到桌面...")
        if tracker is not None:
            with tracker.track("execution", "init_go_home_swipe", step="init"):
                robot_swipe(robot, 0.5, 0.99, 0.5, 0.01)
        else:
            robot_swipe(robot, 0.5, 0.99, 0.5, 0.01)
        tracked_sleep(1, tracker, name="init_after_go_home_sleep", step="init")
        screenshot_b64, _ = get_screenshot_base64(robot, tracker=tracker, step="init")

    print("\n--- Step 4: 获取操作指南 ---")
    if screenshot_b64:
        detector.get_operation_guide(screenshot_b64)
        print("\n📖 完整操作指南内容:")
        print(json.dumps(detector.operation_guide, ensure_ascii=False, indent=2))

    print("\n" + "=" * 60)
    print("✅ 初始化完成")
    print(f"   手机: {detector.phone_brand} {detector.phone_model}")
    print(f"   导航: {detector.nav_mode}")
    print(f"   操作指南: {len(detector.operation_guide)} 项")
    print("=" * 60)

    return detector


def smart_init(robot: RobotInterface, tracker: TimingTracker = None) -> PhoneDetector:

    return _smart_init_impl(robot, tracker=tracker)

# ============================================================
# 主循环
# ============================================================
import os
import re
import json
import base64
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont

# ============================================================
#  调试截图保存（原始 + 标注）
# ============================================================
def save_debug_images(raw_img, step, action,
                      coarse_x=None, coarse_y=None,
                      refined_x=None, refined_y=None,
                      crop_box=None,
                      model_resolution=1000,
                      output_dir=None,
                      tracker: TimingTracker = None,
                      step_idx=None):
    """
    保存调试截图:
      - step{N}_1_original.png       原始截图
      - step{N}_2_annotated.png      标注截图
    crop_box 是像素坐标，coarse/refined 是模型坐标(0~1000)
    """
    if output_dir is None:
        output_dir = debug_dir

    def _save():
        os.makedirs(output_dir, exist_ok=True)
        prefix = f"{output_dir}/step{step:02d}"

        # --- 1. 原始截图 ---
        raw_img.save(f"{prefix}_1_original.png")
        print(f"  📸 原始截图: {prefix}_1_original.png")

        # --- 坐标转换比例 ---
        W, H = raw_img.size
        sx = W / model_resolution    # 模型坐标 → 像素坐标
        sy = H / model_resolution

        # --- 2. 标注截图 ---
        annotated = raw_img.copy()
        draw = ImageDraw.Draw(annotated)
        cross_size = 25
        line_width = 4

        # 红色矩形: 裁剪区域（已经是像素坐标，直接画）
        if crop_box is not None:
            cl, ct, cr, cb = crop_box
            draw.rectangle([cl, ct, cr, cb], outline="red", width=line_width)
            draw.text((cl + 5, ct + 5), "CROP", fill="red")

        # 蓝色十字: 粗坐标（模型坐标 → 像素坐标）
        if coarse_x is not None and coarse_y is not None:
            cx = int(coarse_x * sx)
            cy = int(coarse_y * sy)
            draw.line([(cx - cross_size, cy), (cx + cross_size, cy)],
                      fill="blue", width=line_width)
            draw.line([(cx, cy - cross_size), (cx, cy + cross_size)],
                      fill="blue", width=line_width)
            draw.ellipse([(cx - 15, cy - 15), (cx + 15, cy + 15)],
                         outline="blue", width=3)
            draw.text((cx + 18, cy - 20), f"coarse({coarse_x},{coarse_y})", fill="blue")

        # 绿色十字: 精修坐标（模型坐标 → 像素坐标）
        if refined_x is not None and refined_y is not None:
            rx = int(refined_x * sx)
            ry = int(refined_y * sy)
            draw.line([(rx - cross_size, ry), (rx + cross_size, ry)],
                      fill="green", width=line_width)
            draw.line([(rx, ry - cross_size), (rx, ry + cross_size)],
                      fill="green", width=line_width)
            draw.ellipse([(rx - 15, ry - 15), (rx + 15, ry + 15)],
                         outline="green", width=3)
            draw.text((rx + 18, ry - 20), f"refined({refined_x},{refined_y})", fill="green")

        annotated.save(f"{prefix}_2_annotated.png")
        print(f"  📸 标注截图: {prefix}_2_annotated.png")

    if tracker is not None:
        with tracker.track("localization", "save_debug_images", step=step_idx):
            _save()
    else:
        _save()

# ============================================================
#  二次精定位（修复版）
# ============================================================
def refine_coordinate(raw_img, coarse_x, coarse_y,
                      client,
                      action_desc="", crop_size=300, scale=2,
                      step=0, max_offset=150, model_resolution=1000,
                      tracker: TimingTracker = None):
    """
    对粗坐标进行裁剪放大后二次定位。
    输入输出都是模型坐标(0~model_resolution)，内部转像素坐标裁剪。
    返回: (refined_x, refined_y, crop_box_pixel)
    """
    W, H = raw_img.size
    sx = W / model_resolution    # 模型→像素
    sy = H / model_resolution

    # ---- 模型坐标 → 像素坐标 ----
    pixel_cx = int(coarse_x * sx)
    pixel_cy = int(coarse_y * sy)

    half = crop_size // 2

    # ---- 1. 裁剪（像素空间）----
    left   = max(0, pixel_cx - half)
    top    = max(0, pixel_cy - half)
    right  = min(W, pixel_cx + half)
    bottom = min(H, pixel_cy + half)

    if tracker is not None:
        with tracker.track("localization", "crop_and_scale_local_region", step=step):
            crop = raw_img.crop((left, top, right, bottom))
            crop_w, crop_h = crop.size
            scaled_w = crop_w * scale
            scaled_h = crop_h * scale
            crop_scaled = crop.resize((scaled_w, scaled_h), Image.LANCZOS)
    else:
        crop = raw_img.crop((left, top, right, bottom))
        crop_w, crop_h = crop.size
        scaled_w = crop_w * scale
        scaled_h = crop_h * scale
        crop_scaled = crop.resize((scaled_w, scaled_h), Image.LANCZOS)

    print(f"  🔍 模型坐标({coarse_x},{coarse_y}) → 像素({pixel_cx},{pixel_cy})")
    print(f"  🔍 裁剪区域: ({left},{top})-({right},{bottom}), "
          f"尺寸={crop_w}x{crop_h}, 放大后={scaled_w}x{scaled_h}")

    # ---- 3. 粗坐标在放大裁剪图中的位置 ----
    cx_in_crop = (pixel_cx - left) * scale
    cy_in_crop = (pixel_cy - top) * scale

    # ---- 4. 发给模型 ----
    if tracker is not None:
        with tracker.track("localization", "encode_local_region_base64", step=step):
            buf = BytesIO()
            crop_scaled.save(buf, format="PNG")
            crop_b64 = base64.b64encode(buf.getvalue()).decode()
    else:
        buf = BytesIO()
        crop_scaled.save(buf, format="PNG")
        crop_b64 = base64.b64encode(buf.getvalue()).decode()

    prompt = f"""这是一个放大后的局部截图（{scaled_w}x{scaled_h}像素）。
用户想要执行的操作是: {action_desc}
当前粗略点击位置在图中大约 ({cx_in_crop:.0f}, {cy_in_crop:.0f})。
请仔细观察，给出这个操作目标元素中心的精确坐标。
注意：坐标必须在图片范围内，x: 0~{scaled_w}, y: 0~{scaled_h}。
只返回JSON: {{"x": 数字, "y": 数字}}"""

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{crop_b64}"}},
                {"type": "text", "text": prompt}
            ]
        }
    ]

    if tracker is not None:
        with tracker.track("localization", "vl_refine_coordinate", step=step):
            resp = client.chat.completions.create(
                model="qwen-vl-max",
                messages=messages,
                max_tokens=100,
                temperature=0.0,
            )
    else:
        resp = client.chat.completions.create(
            model="qwen-vl-max",
            messages=messages,
            max_tokens=100,
            temperature=0.0,
        )
    reply = resp.choices[0].message.content.strip()
    print(f"  🔍 精定位回复: {reply}")

    # ---- 5. 解析 ----
    try:
        if tracker is not None:
            with tracker.track("localization", "parse_refine_coordinate_reply", step=step):
                match = re.search(r'\{[^}]+\}', reply)
                coords = json.loads(match.group())
                mx = float(coords["x"])
                my = float(coords["y"])
        else:
            match = re.search(r'\{[^}]+\}', reply)
            coords = json.loads(match.group())
            mx = float(coords["x"])
            my = float(coords["y"])
    except Exception as e:
        print(f"  ⚠️ 精定位解析失败: {e}，使用粗坐标")
        return coarse_x, coarse_y, (left, top, right, bottom)

    # ---- 钳位到裁剪图范围 ----
    mx_clamped = max(0, min(scaled_w - 1, mx))
    my_clamped = max(0, min(scaled_h - 1, my))
    if mx != mx_clamped or my != my_clamped:
        print(f"  ⚠️ 模型坐标越界! ({mx},{my}) → 钳位({mx_clamped},{my_clamped})"
              f"  [范围: {scaled_w}x{scaled_h}]")
        mx, my = mx_clamped, my_clamped

    # ---- 6. 映射回像素坐标 ----
    refined_pixel_x = int(left + mx / scale)
    refined_pixel_y = int(top  + my / scale)
    refined_pixel_x = max(0, min(W - 1, refined_pixel_x))
    refined_pixel_y = max(0, min(H - 1, refined_pixel_y))

    # ---- 7. 像素坐标 → 模型坐标 ----
    refined_x = int(refined_pixel_x / sx)
    refined_y = int(refined_pixel_y / sy)
    refined_x = max(0, min(model_resolution - 1, refined_x))
    refined_y = max(0, min(model_resolution - 1, refined_y))

    # ---- 偏移检查（模型坐标空间）----
    offset = ((refined_x - coarse_x)**2 + (refined_y - coarse_y)**2) ** 0.5
    print(f"  🎯 坐标精修: ({coarse_x},{coarse_y}) → ({refined_x},{refined_y})  偏移={offset:.0f}")

    if offset > max_offset:
        print(f"  ⚠️ 偏移过大({offset:.0f} > {max_offset})，回退粗坐标！")
        refined_x, refined_y = coarse_x, coarse_y

    # crop_box 返回像素坐标，给 save_debug_images 画红框用
    return refined_x, refined_y, (left, top, right, bottom)


def run_task(robot: RobotInterface, task: str, detector: PhoneDetector = None, max_steps: int = 25):
    tracker = TimingTracker(task_name=task)
    tracker.meta = {
        "robot_ip": ROBOT_IP,
        "model": MODEL,
        "model_resolution": MODEL_RESOLUTION,
        "max_steps": max_steps,
        "debug_dir": debug_dir,
        "report_stage": "task"
    }
    tracker.start_run()

    print(f"\n{'='*60}")
    print(f"📋 任务: {task}")
    print(f"{'='*60}\n")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def save_screenshot(img, name):
        if img is None:
            return
        filename = f"{debug_dir}/step{step:02d}.png"
        if tracker is not None:
            with tracker.track("control", "save_step_screenshot", step=step, extra={"name": name, "path": filename}):
                if hasattr(img, 'save'):
                    img.save(filename)
                else:
                    cv2.imwrite(filename, img)
        else:
            if hasattr(img, 'save'):
                img.save(filename)
            else:
                cv2.imwrite(filename, img)
        print(f"  💾 已保存: {filename}")

    try:
        _, raw_img = get_screenshot_base64(robot, tracker=tracker, step=0)
        step = 0
        save_screenshot(raw_img, "step00_initial")
        if raw_img is not None and is_screen_black(raw_img):
            wake_up_phone(robot, tracker=tracker, step=0)
            tracked_sleep(2, tracker, name="after_initial_wake_sleep", step=0)

        # ===== 把手机信息 + 操作指南强行塞进模型上下文 =====
        phone_context = ""
        guide_json = "{}"

        if detector:
            phone_context = f"""
## 当前设备信息
- 平台: {detector.platform}
- 品牌: {detector.phone_brand}
- 型号: {detector.phone_model}
- 系统版本: {detector.os_version}
- 导航模式: {detector.nav_mode}
"""
            if detector.operation_guide:
                guide_json = json.dumps(detector.operation_guide, ensure_ascii=False, indent=2)

        system = f"""{SYSTEM_PROMPT}

{phone_context}

## 已检测到的设备操作指南（最高优先级，必须优先遵循）
{guide_json}

## 强制规则
1. 每次操作前你必须先写【观察】【分析】【决策】【操作】四段话，然后再写 <tool_call>。
2. 如果你只输出 <tool_call> 而不写观察分析，操作将被拒绝。
3. 你必须优先使用"已检测到的设备操作指南"，不要凭一般安卓经验猜测。
4. 如果操作指南里已经定义了 open_app_drawer / go_home / go_back / scroll_up / scroll_down，就优先按那个来。
5. 不要默认左右滑动桌面翻页。
6. 只有当截图明确显示"需要桌面翻页"并且当前任务确实需要时，才允许左右滑动桌面。
7. 如果当前桌面上已有 Chrome、Google、天气、小组件等可直接完成任务的入口，优先直接点击，不要先翻页。
8. 如果桌面上没有目标App，优先考虑：
   - 打开应用抽屉
   - 点击 Chrome / Google 搜索
   - 使用操作指南中的推荐入口
9. 可用动作类型：left_click / double_click / long_press / left_click_drag / voice_input / key / wait / terminate / answer
10. 不要使用 "system" 动作。
"""

        messages = [{"role": "system", "content": system}]
        last_actions = []

        for step in range(1, max_steps + 1):
            print(f"\n--- 第 {step}/{max_steps} 步 ---")

            print("  📸 截图...")
            screenshot_b64, raw_img = get_screenshot_base64(robot, tracker=tracker, step=step)
            save_screenshot(raw_img, f"step{step:02d}")
            if screenshot_b64 is None:
                tracked_sleep(2, tracker, name="retry_after_missing_screenshot", step=step)
                continue

            if step == 1:
                text_msg = f"""任务：{task}

请严格结合"设备操作指南"决策，并按下面格式回复：

【观察】当前屏幕是什么界面？你能看到哪些App图标/按钮/文字？请具体列出。
【分析】根据截图和设备操作指南，要完成「{task}」，最合理的下一步是什么？
【决策】优先判断是否应该：
- 直接点击现有App
- 打开应用抽屉
- 进入浏览器搜索
- 返回桌面
【操作】给出本步唯一动作，并说明为什么

然后输出 <tool_call>...</tool_call>

注意：
- 不要默认左右滑动桌面翻页
- 如果操作指南里说"应用抽屉=从屏幕底部向上滑动"，就优先考虑这个方式
- 如果当前桌面已有 Chrome / Google / 天气入口，优先直接点击
- 如果当前界面存在明显的麦克风/语音输入按钮，且任务需要输入文字、搜索内容、发送消息，必须使用 voice_input
"""
            else:
                repeat_warn = ""
                if len(last_actions) >= 2 and last_actions[-1] == last_actions[-2]:
                    repeat_warn = "\n⚠️ 你上一步和上上步做了相同操作！屏幕没变化说明操作无效，必须换一种方式！"

                text_msg = f"""执行操作后的新截图。{repeat_warn}

请严格结合"设备操作指南"继续决策，并按格式回复：

【观察】屏幕发生了什么变化？当前是什么界面？
【分析】上一步操作是否成功？距离完成「{task}」还差什么？
【决策】下一步最合理的唯一动作是什么？为什么？
【操作】具体描述动作

然后输出 <tool_call>...</tool_call>

注意：
- 不要默认左右滑动桌面翻页
- 如果已有明确可点击入口，优先点击
- 如果当前界面是桌面且找不到目标，再优先考虑应用抽屉或浏览器搜索
-如果当前界面不是桌面，而是在某个错误 App 内，请先返回桌面，不要直接打开应用抽屉。
- 如果当前界面存在明显的麦克风/语音输入按钮，且任务需要输入文字、搜索内容、发送消息，必须使用 voice_input
"""

            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{screenshot_b64}"}},
                    {"type": "text", "text": text_msg}
                ]
            })

            print("  🤖 调用模型...")
            try:
                with tracker.track("decision", "main_vl_decision", step=step):
                    resp = client.chat.completions.create(
                        model=MODEL,
                        messages=messages,
                        extra_body={"vl_high_resolution_images": True}
                    )
                reply = resp.choices[0].message.content
                print(f"  📝 回复:\n{textwrap.indent(reply, '     ')}\n")
            except Exception as e:
                print(f"  ❌ API 错误: {e}")
                tracked_sleep(3, tracker, name="after_api_error_sleep", step=step)
                continue

            messages.append({"role": "assistant", "content": reply})

            # ===== 如果没输出思考过程，要求重答 =====
            has_thinking = all(tag in reply for tag in ["【观察】", "【分析】", "【决策】", "【操作】"])
            if not has_thinking and "<tool_call>" in reply:
                print("  ⚠️ 模型未完整输出思考过程，要求重新回答")
                messages.append({
                    "role": "user",
                    "content": "你必须先写【观察】【分析】【决策】【操作】四段，再输出 tool_call。请重新回答。"
                })
                try:
                    with tracker.track("decision", "main_vl_redo_due_to_format", step=step):
                        resp2 = client.chat.completions.create(
                            model=MODEL,
                            messages=messages,
                            extra_body={"vl_high_resolution_images": True}
                        )
                    reply = resp2.choices[0].message.content
                    print(f"  📝 重新回复:\n{textwrap.indent(reply, '     ')}\n")
                    messages.append({"role": "assistant", "content": reply})
                except Exception as e:
                    print(f"  ❌ 重试失败: {e}")

            tool_call = parse_response(reply)
            if not tool_call:
                print("  ⚠️ 解析失败，提示模型重试")
                messages.append({
                    "role": "user",
                    "content": "你的 tool_call 无效。当前系统已禁用 type。若你要进行语音输入，请使用 voice_input，并同时提供 coordinate（麦克风按钮坐标）和 text（要说的话）。请重新观察当前屏幕后重新输出。"
                })
                continue

            args = tool_call.get("arguments", {})
            action = args.get("action", "")

            if action == "system":
                print("  ⚠️ 'system'不是有效动作，要求模型重选")
                messages.append({
                    "role": "user",
                    "content": "\"system\"不是有效动作！请使用 left_click / left_click_drag / voice_input / key / wait / terminate / answer 中的一个。"
                })
                continue

            # ===== 更细粒度拦截：只拦"无依据的默认横向翻页" =====
            if detector and detector.operation_guide and action == "left_click_drag":
                sc = args.get("start_coordinate", [])
                ec = args.get("coordinate", [])
                if len(sc) == 2 and len(ec) == 2:
                    horizontal_swipe = abs(sc[0] - ec[0]) > 300 and abs(sc[1] - ec[1]) < 150

                    if horizontal_swipe:
                        decision_match = re.search(r'【决策】\s*(.+)', reply)
                        operation_match = re.search(r'【操作】\s*(.+)', reply)
                        decision_text = decision_match.group(1).strip() if decision_match else ""
                        operation_text = operation_match.group(1).strip() if operation_match else ""
                        merged_text = f"{decision_text} {operation_text}"

                        platform = (getattr(detector, "platform", "") or "").lower()

                        state_info_now = detector.detect_screen_state(screenshot_b64) if screenshot_b64 else {}
                        current_state_now = state_info_now.get("state", "unknown")

                        ios_home_page_turn = (
                            platform == "ios"
                            and current_state_now in {"home_screen", "app_library"}
                            and any(k in merged_text for k in [
                                "主屏向左翻页", "主屏向右翻页",
                                "看右边页面", "看左边页面",
                                "翻到下一页", "翻到上一页",
                                "App Store", "Spotlight"
                            ])
                        )

                        android_home_page_turn = (
                            platform == "android"
                            and current_state_now == "home_screen"
                            and any(k in merged_text for k in [
                                "桌面向左翻页", "桌面向右翻页",
                                "看下一页", "看上一页"
                            ])
                        )

                        if ios_home_page_turn or android_home_page_turn:
                            print("  ✅ 横向滑动有明确依据，允许执行")
                        else:
                            print("  ⚠️ 检测到无明确依据的横向滑动，要求模型重新决策")
                            messages.append({
                                "role": "user",
                                "content": "你这一步的横向滑动缺乏充分依据。只有在当前确实处于主屏/应用列表，且明确需要翻页查找目标时，才允许横向滑动。否则请优先考虑当前可见入口、返回、回桌面、Spotlight/App Store或其他更直接方式，再重新输出。"
                            })
                            continue

            # ===== 二次精定位：对 left_click 动作进行坐标精修 =====
            crop_box = None
            coarse_x, coarse_y = None, None
            refined_x, refined_y = None, None

            if action in ("left_click", "double_click", "long_press") and raw_img is not None:
                coord = args.get("coordinate")
                if coord and len(coord) == 2:
                    coarse_x, coarse_y = int(coord[0]), int(coord[1])

                    # 从模型回复中提取操作描述，作为精定位提示
                    operation_match = re.search(r'【操作】\s*(.+?)(?:\n|$)', reply)
                    action_desc = operation_match.group(1).strip() if operation_match else ""

                    print(f"  🔍 启动二次精定位: 粗坐标=({coarse_x},{coarse_y})")
                    refined_x, refined_y, crop_box = refine_coordinate(
                        raw_img, coarse_x, coarse_y,
                        client=client,
                        action_desc=action_desc,
                        crop_size=300,
                        scale=2,
                        step=step,
                        max_offset=150,
                        tracker=tracker,
                    )
                    # 用精修坐标覆盖原坐标
                    args["coordinate"] = [refined_x, refined_y]

                    # ===== 保存调试截图（原始 + 标注）=====
                    save_debug_images(
                        raw_img, step, action,
                        coarse_x=coarse_x, coarse_y=coarse_y,
                        refined_x=refined_x, refined_y=refined_y,
                        crop_box=crop_box,
                        output_dir=debug_dir,
                        tracker=tracker,
                        step_idx=step,
                    )

            action_key = (action, str(args.get("coordinate")), str(args.get("start_coordinate", "")))
            last_actions.append(action_key)

            if len(last_actions) >= 3 and all(a == last_actions[-1] for a in last_actions[-3:]):
                print("  🚨 连续3次相同动作，强制回桌面！")
                with tracker.track("execution", "force_go_home_after_repeated_actions", step=step):
                    robot.swipe(0.5, 0.95, 0.5, 0.4)
                tracked_sleep(2, tracker, name="after_forced_home_sleep", step=step)
                last_actions.clear()
                messages.append({
                    "role": "user",
                    "content": "你连续3次做了相同操作无效，已自动返回桌面。请重新观察屏幕，换一种方式完成任务。"
                })
                continue

            result = execute_action(robot, args, tracker=tracker, step=step)
            if result == "DONE":
                tracker.end_run()
                tracker.save()
                print(f"\n🎉 完成！共 {step} 步")
                return True

            tracked_sleep(2, tracker, name="post_action_sleep", step=step)

            if len(messages) > 14:
                messages = [messages[0]] + messages[-10:]

        print(f"\n⚠️ 超过 {max_steps} 步")
        tracker.end_run()
        tracker.save()
        return False

    except Exception:
        tracker.end_run()
        tracker.save()
        raise
# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    print("🤖 机械臂手机自动化 v3.1 (调试增强版)")
    print(f"📡 {ROBOT_IP}")
    print(f"🔧 坐标翻转: FLIP_X={FLIP_X}, FLIP_Y={FLIP_Y}")

    pre_task_tracker = TimingTracker(task_name="startup")
    pre_task_tracker.meta = {
        "robot_ip": ROBOT_IP,
        "model": MODEL,
        "debug_dir": debug_dir,
        "report_stage": "pre_task",
    }
    pre_task_tracker.start_run()

    with pre_task_tracker.track("control", "scan_devices", step="pre_task"):
        devices = scan_devices()
    print(f"设备: {devices}")

    robot = RobotInterface(ROBOT_IP, rotate=ROBOT_ROTATE)
    with pre_task_tracker.track("execution", "robot_get_status", step="pre_task"):
        status = robot.get_status()
    print(f"状态: {status}")

    detector = smart_init(robot, tracker=pre_task_tracker)

    pre_task_tracker.end_run()
    pre_task_tracker.save()

    while True:
        print("" + "-" * 40)
        print("命令: 直接输入任务 | q=退出 | r=复位 | d=重新检测 | apps=查看应用 | drawer=打开抽屉 | cal=坐标校准")
        task = input(">>> ").strip()

        if task == 'q':
            robot.reset_device()
            break
        elif task == 'r':
            print(robot.reset_device())
        elif task == 'd':
            redetect_tracker = TimingTracker(task_name="re_detect")
            redetect_tracker.meta = {
                "robot_ip": ROBOT_IP,
                "model": MODEL,
                "debug_dir": debug_dir,
                "report_stage": "pre_task",
            }
            redetect_tracker.start_run()
            detector = smart_init(robot, tracker=redetect_tracker)
            redetect_tracker.end_run()
            redetect_tracker.save()
        elif task == 'cal':
            calibrate_coordinates(robot)
        elif task == 'drawer':
            if detector.operation_guide:
                detector.execute_guide_action("open_app_drawer")
            else:
                print("没有操作指南，先执行 d 重新检测")
        elif task == 'apps':
            if detector.operation_guide:
                detector.execute_guide_action("open_app_drawer")
                tracked_sleep(2, None, name="apps_after_drawer_sleep", step="apps")
                b64, _ = get_screenshot_base64(robot, tracker=None, step="apps")
                if b64:
                    result = detector.detect_screen_state(b64)
                    print(f"  可见应用: {result.get('visible_apps', [])}")
        elif task:
            run_task(robot, task, detector=detector)
