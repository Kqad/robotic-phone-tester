# robotic-phone-tester

> **AI-driven robotic-arm phone automation testing.** A vision LLM
> looks at a top-down camera view of a real phone, decides what to
> do (tap / double-tap / long-press / swipe / voice-input / home /
> reset), and a robotic arm executes the action. Step-by-step screenshots
> + latency reports + PASS/FAIL verdict at the end.

Two ways to drive it:
- **CLI mode** — run the main script, type a test task at the prompt.
- **Web UI mode** — drop one or many test cases into a browser, watch
  screenshots + live progress + verdicts.

---

## Why

Pure-software phone automation (ADB, Appium, …) breaks on devices
that don't expose a debug bridge, on lock screens that need real
biometrics, and on rooting-restricted enterprise builds. A
**physical** arm + a **vision model** sidesteps all of that — to the
phone, the test is indistinguishable from a human finger.

This project is the glue between three pieces:
1. an **overhead camera** that screen-grabs the phone face,
2. a **vision-capable LLM** that decides the next action from that
   screenshot + the natural-language test task,
3. a **robotic arm** that performs the decided action on the phone.

Plus the bookkeeping: per-step screenshot log, latency tracker,
heuristic state detection (lock screen / desktop / inside an app /
app drawer / black screen + auto-wake), pass/fail verdict and a
timing report at the end.

---

## End-to-end flow

```
connect to robot arm
  ↓
phone screen capture (overhead camera)
  ↓
state detection: lock / desktop / app / app-drawer / black
  ↓
detect brand + OS (Android vendor variant / iOS) → load device guide
  ↓
USER inputs the test task (natural language, CLI or Web)
  ↓
LLM looks at the screenshot + task → emits next action
  ↓
action parser → tap | double-tap | long-press | swipe | voice |
                home | reset-arm
  ↓
robot arm executes
  ↓
log step (screenshot + decision + duration)
  ↓
loop until PASS / FAIL
  ↓
write timing report
```

---

## Supported actions

- Phone screen capture (overhead camera)
- Black-screen detection + auto-wake
- Phone brand / OS detection
- State recognition (desktop / inside an app / lock / app drawer)
- Tap
- Double-tap
- Long-press
- Swipe
- Voice input (TTS through a speaker pointed at the phone mic)
- Return to home
- Reset-arm to safe pose
- Per-step screenshot logging
- PASS / FAIL verdict
- Latency / timing report

---

## Requirements

### Hardware

- A Windows PC (Linux works too with minor path tweaks)
- A robotic arm with networked control (the default protocol is the
  manufacturer's HTTP API on `:8888`)
- A target phone
- An overhead camera (USB or the arm's built-in vision module)
- PC + arm on the same LAN

### Network

The PC needs to be on the same LAN as the robot arm.

Configure your arm's IP via `.env`:
```
ROBOT_ARM_IP=192.168.1.100
ROBOT_ARM_PORT=8888
```

Sanity-check arm connectivity in a browser:
```
http://<ROBOT_ARM_IP>:<ROBOT_ARM_PORT>/api/status
```

If you see a JSON status response, the PC can talk to the arm.

### Software

- Python 3.10+
- A vision-capable LLM endpoint (OpenAI-compatible). Tested with
  GPT-4o, Claude 3.5 Sonnet, Qwen3-VL-Plus.

---

## Install

```bash
git clone https://github.com/Kqad/robotic-phone-tester
cd robotic-phone-tester

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env — set LLM_API_KEY, ROBOT_ARM_IP at minimum.
```

---

## Run

### CLI mode

```bash
python lgb.py
```
Then type your test task at the prompt, e.g.:
```
请打开微信，进入"扫一扫"，截图后返回桌面
```

### Web UI mode

```bash
python ui_app.py
# open http://localhost:8000
```
Drop one or many cases into the textarea, hit Run, watch the live
screenshots and per-case results.

### Calibration

If your arm + camera setup is new, run:
```bash
python calibrate.py
```
This walks you through the touch-point calibration (camera-pixel ↔
arm-coordinate mapping) and writes `calibration.json` locally.
**`calibration.json` is gitignored** — it's specific to your rig.

---

## Project layout

```
robotic-phone-tester/
├── README.md
├── LICENSE
├── requirements.txt
├── .env.example
├── .gitignore
├── lgb.py                       main CLI entry
├── ui_app.py                    Web UI entry (Flask or similar — see file)
├── gui_final_no_type.py         alternative GUI front (Tk / Qt)
├── calibrate.py                 arm ↔ camera calibration walkthrough
├── timing_tracker.py            per-step latency recorder
├── test.py                      sanity tests
├── templates/                   web UI HTML templates
└── static/                      web UI static assets
```

---

## Customising

- **Different arm vendor**: re-implement the small HTTP shim in
  `lgb.py` that talks to `/api/status` + `/api/move`. The decision
  layer (LLM + parser) is hardware-agnostic.
- **Different camera**: the overhead-camera capture lives in one
  function in `lgb.py`; swap it for an OpenCV / phone-camera /
  whatever-you-have stream.
- **Different LLM**: change `LLM_BASE_URL` + `LLM_MODEL` in
  `.env`. The agent uses the standard OpenAI chat-completions shape.

---

## Limitations

- Voice input requires a speaker physically pointed at the phone mic —
  no virtual TTS path into the phone.
- Calibration is per-rig and must be redone if you move the camera or
  reseat the phone.
- State recognition is heuristic (matches against known top-bar /
  navigation-bar pixel patterns). Unusual launchers might confuse it
  — extend the patterns in the state-detection block of `lgb.py`.
- Single-arm, single-phone in the current code. Multi-rig orchestration
  is on the roadmap.

---

## License

[MIT](./LICENSE)
