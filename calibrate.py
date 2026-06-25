#!/usr/bin/env python3
"""
视觉坐标 ↔ 机械臂点击 校准脚本
流程：截屏 → LLM识别目标坐标 → 机械臂点击 → 用户反馈偏差 → 计算补偿
"""

import json
import time
import base64
import os
from openai import OpenAI
from lgb import RobotInterface, scan_devices

# ★★★ 改成你的实际导入 ★★★
ROBOT_IP = "<your-robot-arm-ip>"
ROBOT_ROTATE = 90
API_KEY = "sk-a525551e8ea74b8a938b62a34a37f285"
MODEL = "gui-plus-2026-02-26"
MODEL_RESOLUTION = 1000

client = OpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)



CALIBRATION_FILE = "calibration.json"



def screenshot_to_base64(robot):
    """用 lgb 里的 get_transform_image 截图并转 base64"""
    path = "calibration_screenshot.jpg"
    image_data = robot.get_transform_image(pre_move=True, save_path=path)
    return base64.b64encode(image_data).decode(), path


def ask_llm_for_coordinate(base64_img, target_description):
    """让LLM返回目标在截图中的坐标(0~1)"""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一个精确的屏幕坐标标注工具。"
                    "用户会给你一张手机截图和一个目标描述。"
                    "你需要返回该目标在图片中的精确坐标。"
                    "坐标用0~1的比例表示，(0,0)是左上角，(1,1)是右下角。"
                    "只返回JSON格式：{\"x\": 0.xxx, \"y\": 0.xxx}"
                    "不要返回任何其他内容。"
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_img}"},
                    },
                    {
                        "type": "text",
                        "text": f"请返回以下目标的精确中心坐标：{target_description}",
                    },
                ],
            },
        ],
        max_tokens=100,
    )

    text = resp.choices[0].message.content.strip()
    # 提取JSON
    if "{" in text:
        text = text[text.index("{"):text.rindex("}") + 1]
    result = json.loads(text)
    return result["x"], result["y"]


def apply_cal(x, y, cal):
    """应用校准：模型坐标 → 机械臂坐标"""
    ax = x * cal["scale_x"] + cal["offset_x"]
    ay = y * cal["scale_y"] + cal["offset_y"]
    return max(0.0, min(1.0, ax)), max(0.0, min(1.0, ay))


def main():
    robot = RobotInterface(ROBOT_IP)

    print("🔧 视觉坐标 ↔ 机械臂 校准工具")
    print("=" * 50)
    print("前提：手机上已打开一个有键盘的界面")
    print("流程：截屏 → 你说点哪个键 → LLM返回坐标 → 机械臂点击 → 你反馈偏差")
    print("=" * 50)

    # 记录每次校准的数据：(LLM坐标, 实际正确坐标)
    calibration_data = []

    # 第1步：截屏
    print("\n📸 正在截屏...")
    b64, img_path = screenshot_to_base64(robot)
    print(f"  截图已保存: {img_path}")
    print("  请确认截图内容正确（可以打开图片看看）\n")

    while True:
        print("-" * 40)
        target = input("🎯 输入要点击的目标（如\"W键\"\"发送按钮\"），输入 q 结束校准: ").strip()
        if target.lower() == 'q':
            break

        # 调LLM获取坐标
        print(f"  🤖 正在让LLM识别 [{target}] 的坐标...")
        try:
            lx, ly = ask_llm_for_coordinate(b64, target)
        except Exception as e:
            print(f"  ❌ LLM调用失败: {e}")
            continue

        print(f"  📍 LLM返回坐标: ({lx:.4f}, {ly:.4f})")

        # 机械臂点击
        input(f"  按回车 → 机械臂点击 ({lx:.4f}, {ly:.4f})...")
        robot.move_click(lx, ly)
        time.sleep(0.5)

        # 用户反馈
        print(f"\n  手指点准了吗？")
        print(f"  y = 点准了")
        print(f"  偏差方向: l/r/u/d (左/右/上/下)")
        print(f"  或输入实际应该的坐标如: 0.35,0.72")
        print(f"  s = 跳过这个点")

        actual_x, actual_y = lx, ly

        while True:
            fb = input(f"  反馈: ").strip().lower()

            if fb == 'y':
                actual_x, actual_y = lx, ly
                break
            elif fb == 's':
                actual_x, actual_y = None, None
                break
            elif fb == 'l':
                actual_x -= 0.02
                print(f"    调整后: ({actual_x:.4f}, {actual_y:.4f})")
                input(f"    按回车重新点击...")
                robot.move_click(actual_x, actual_y)
            elif fb == 'r':
                actual_x += 0.02
                print(f"    调整后: ({actual_x:.4f}, {actual_y:.4f})")
                input(f"    按回车重新点击...")
                robot.move_click(actual_x, actual_y)
            elif fb == 'u':
                actual_y -= 0.02
                print(f"    调整后: ({actual_x:.4f}, {actual_y:.4f})")
                input(f"    按回车重新点击...")
                robot.move_click(actual_x, actual_y)
            elif fb == 'd':
                actual_y += 0.02
                print(f"    调整后: ({actual_x:.4f}, {actual_y:.4f})")
                input(f"    按回车重新点击...")
                robot.move_click(actual_x, actual_y)
            elif ',' in fb:
                try:
                    actual_x, actual_y = map(float, fb.split(','))
                    print(f"    设为: ({actual_x:.4f}, {actual_y:.4f})")
                    input(f"    按回车点击验证...")
                    robot.move_click(actual_x, actual_y)
                except:
                    print("    格式错误，用 0.35,0.72 这样的格式")
                    continue
            else:
                print("    无效输入")
                continue

        if actual_x is not None:
            calibration_data.append({
                "target": target,
                "llm_x": lx,
                "llm_y": ly,
                "actual_x": actual_x,
                "actual_y": actual_y,
                "diff_x": actual_x - lx,
                "diff_y": actual_y - ly,
            })
            print(f"  ✓ 记录: LLM({lx:.4f},{ly:.4f}) → 实际({actual_x:.4f},{actual_y:.4f})"
                  f"  偏差({actual_x - lx:+.4f}, {actual_y - ly:+.4f})")

        # 是否需要重新截屏（点击后屏幕可能变了）
        rescan = input("\n  需要重新截屏吗？(y/n，回车=n): ").strip().lower()
        if rescan == 'y':
            print("  📸 重新截屏...")
            b64, img_path = screenshot_to_base64(robot)
            print(f"  截图已更新: {img_path}")

    # ========== 计算校准参数 ==========
    if len(calibration_data) < 2:
        print("\n⚠️ 数据点太少（至少需要2个），无法计算校准参数")
        print("  收集到的数据:")
        for d in calibration_data:
            print(f"    {d['target']}: 偏差({d['diff_x']:+.4f}, {d['diff_y']:+.4f})")
        return

    print(f"\n\n📊 校准数据（共{len(calibration_data)}个点）")
    print("-" * 60)

    for d in calibration_data:
        print(f"  {d['target']:10s}  LLM({d['llm_x']:.4f},{d['llm_y']:.4f})"
              f" → 实际({d['actual_x']:.4f},{d['actual_y']:.4f})"
              f"  偏差({d['diff_x']:+.4f},{d['diff_y']:+.4f})")

    # 方法1：简单平均偏移（如果偏差比较均匀）
    avg_dx = sum(d["diff_x"] for d in calibration_data) / len(calibration_data)
    avg_dy = sum(d["diff_y"] for d in calibration_data) / len(calibration_data)

    print(f"\n  📏 平均偏差: x={avg_dx:+.4f}, y={avg_dy:+.4f}")

    # 方法2：线性回归（更精确）
    # actual = llm * scale + offset
    # 用最小二乘法
    n = len(calibration_data)
    sum_lx = sum(d["llm_x"] for d in calibration_data)
    sum_ly = sum(d["llm_y"] for d in calibration_data)
    sum_ax = sum(d["actual_x"] for d in calibration_data)
    sum_ay = sum(d["actual_y"] for d in calibration_data)
    sum_lx2 = sum(d["llm_x"] ** 2 for d in calibration_data)
    sum_ly2 = sum(d["llm_y"] ** 2 for d in calibration_data)
    sum_lx_ax = sum(d["llm_x"] * d["actual_x"] for d in calibration_data)
    sum_ly_ay = sum(d["llm_y"] * d["actual_y"] for d in calibration_data)

    # scale_x = (n*sum(lx*ax) - sum(lx)*sum(ax)) / (n*sum(lx^2) - sum(lx)^2)
    denom_x = n * sum_lx2 - sum_lx ** 2
    denom_y = n * sum_ly2 - sum_ly ** 2

    if abs(denom_x) > 1e-10 and abs(denom_y) > 1e-10:
        scale_x = (n * sum_lx_ax - sum_lx * sum_ax) / denom_x
        offset_x = (sum_ax - scale_x * sum_lx) / n
        scale_y = (n * sum_ly_ay - sum_ly * sum_ay) / denom_y
        offset_y = (sum_ay - scale_y * sum_ly) / n
    else:
        # 数据不够分散，用简单偏移
        scale_x, scale_y = 1.0, 1.0
        offset_x, offset_y = avg_dx, avg_dy

    cal = {
        "scale_x": round(scale_x, 6),
        "scale_y": round(scale_y, 6),
        "offset_x": round(offset_x, 6),
        "offset_y": round(offset_y, 6),
    }

    print(f"\n  📐 线性校准参数:")
    print(f"     actual_x = llm_x * {cal['scale_x']} + ({cal['offset_x']})")
    print(f"     actual_y = llm_y * {cal['scale_y']} + ({cal['offset_y']})")

    # 保存
    with open(CALIBRATION_FILE, "w") as f:
        json.dump(cal, f, indent=2)
    print(f"\n✅ 已保存到 {CALIBRATION_FILE}")

    # ========== 验证 ==========
    print("\n\n📌 验证校准效果")
    print("-" * 40)
    verify = input("是否用校准后的参数重新点几个键验证？(y/n): ").strip().lower()

    if verify == 'y':
        print("  📸 重新截屏...")
        b64, img_path = screenshot_to_base64(robot)

        while True:
            target = input("\n  🎯 验证目标（q退出）: ").strip()
            if target.lower() == 'q':
                break

            try:
                lx, ly = ask_llm_for_coordinate(b64, target)
            except Exception as e:
                print(f"  ❌ {e}")
                continue

            # 应用校准
            ax, ay = apply_cal(lx, ly, cal)
            print(f"  LLM({lx:.4f},{ly:.4f}) → 校准后({ax:.4f},{ay:.4f})")
            input(f"  按回车点击...")
            robot.move_click(ax, ay)

            ok = input(f"  准确吗？(y/n): ").strip().lower()
            if ok == 'y':
                print("  ✓ OK")
            else:
                print("  ✗ 还有偏差，可能需要更多校准点")

    # 使用说明
    print(f"""
{'='*50}
🔧 在主程序中使用:

import json
with open("{CALIBRATION_FILE}") as f:
    CAL = json.load(f)

def calibrate(x, y):
    cx = x * CAL["scale_x"] + CAL["offset_x"]
    cy = y * CAL["scale_y"] + CAL["offset_y"]
    return max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy))

# 所有 robot.move_click(x, y) 前加:
x, y = calibrate(x, y)
robot.move_click(x, y)
{'='*50}
""")


if __name__ == "__main__":
    main()