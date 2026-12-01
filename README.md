# Pond Guard: Bird and Wildlife Detection for a Fish Pond

> Camera system that watches a fish pond and raises an alarm when herons and other predators arrive.

A camera system that watches a pond and raises an alert when birds such as **herons**, or other animals such as **cats and nutria**, enter a marked zone around the water. It runs a custom-trained **YOLOv8** model, applies zone and dwell-time rules to cut false alarms, records a clip of every event, and can fire a GPIO output (for a deterrent such as a sprinkler or buzzer) on a Raspberry Pi.

Everything is managed from a browser dashboard: live view, a polygon zone editor, config editing, and an event list where each detection can be marked correct or wrong for later retraining.

<p align="center">
  <img src="docs/dashboard.gif" width="800" alt="Pond Guard web dashboard running live detection"/>
  <br/><i>Web dashboard: live detection with the zone overlay, confidence control and FPS counter</i>
</p>

**Contents:** [At a glance](#at-a-glance) · [Technical overview](#technical-overview) · [Getting started](#getting-started)

---

## At a glance

**What it is.** A YOLOv8 camera system that detects birds such as herons, and animals such as cats and nutria, entering a marked zone around a pond. It records each event, can trigger a deterrent through GPIO, and is run from a web dashboard.

**Why it matters.** Herons and other predators can empty a fish pond quickly. Zone and dwell-time rules make the alarm fire only when an animal actually stays at the water.

**Highlights**

- Custom-trained YOLOv8 detector for heron, cat, nutria and person
- Polygon zone editor drawn on the live feed, plus dwell-time filtering
- Event clips, thumbnails and correct / wrong feedback for retraining
- GPIO deterrent output and MQTT publishing

**Stack:** Python, YOLOv8, OpenCV, Flask, SQLite, Shapely, MQTT, Raspberry Pi

---

## Technical overview

### How it works

```mermaid
flowchart LR
    CAM[Camera] --> YOLO[YOLOv8 detector<br/>heron / cat / nutria / person]
    YOLO --> ZONE{Inside the<br/>pond zone?}
    ZONE -- no --> DROP[Ignore]
    ZONE -- yes --> DWELL{Stayed longer than<br/>dwell time?}
    DWELL -- no --> DROP
    DWELL -- yes --> EVENT[Event]
    EVENT --> REC[Save video clip<br/>+ thumbnail]
    EVENT --> DB[(SQLite log)]
    EVENT --> GPIO[GPIO deterrent]
    EVENT --> MQTT[MQTT message]
    REC --> UI[Flask dashboard<br/>review: correct / wrong]
    DB --> UI
```

1. **Detect.** A YOLOv8 model trained on pond footage finds herons, cats, nutria and people in each frame.
2. **Filter by zone.** Only detections whose box overlaps the pond polygon (drawn in the ROI editor) count.
3. **Filter by time.** An object must stay in the zone for the configured dwell time, so a bird flying past is ignored.
4. **Act.** The event is logged to SQLite, a clip and thumbnail are saved, a GPIO pin is pulsed, and an MQTT message is published.
5. **Review.** The dashboard lists every event with its clip, so wrong detections can be flagged and fed back into training.

The detector also includes single-view height estimation (vanishing point plus a reference box), used to tell people apart by size.

### Features

- Custom YOLOv8 detector with adjustable confidence from the dashboard
- Polygon zone (ROI) editor drawn directly on the live feed
- Dwell-time and overlap thresholds to suppress false alarms
- Automatic event recording with thumbnails and an event browser
- Correct / wrong feedback on each event for retraining
- GPIO trigger with cooldown for a physical deterrent on Raspberry Pi
- MQTT publishing for home-automation integration
- Full config editor in the browser (`config/config.yaml`)

<p align="center">
  <img src="docs/dashboard.jpg" width="800" alt="Dashboard screenshot"/>
</p>

### Project structure

```
pond-project/
├── src/
│   ├── app.py              # Flask web app and API
│   ├── inference.py        # YOLOv8 inference wrapper
│   ├── child_logic.py      # Zone, dwell-time and height rules
│   ├── video_recorder.py   # Event clip recording
│   ├── db_handler.py       # SQLite event log
│   ├── gpio_control.py     # Raspberry Pi deterrent output
│   ├── mqtt_safe.py        # Non-blocking MQTT client
│   ├── set_roi.py          # Zone setup helper
│   └── calibrate.py        # Camera calibration for height estimation
├── scripts/run_child_monitor.py  # Detection loop used by the web app
├── config/config.yaml      # Camera, model, zone and threshold settings
├── web/                    # Dashboard templates and static files
├── models/best.pt          # Trained YOLOv8 weights
└── docs/                   # Demo video and screenshots
```

### Tech stack

Python · YOLOv8 (Ultralytics) · PyTorch · OpenCV · Flask · SQLite · Shapely · MQTT (paho) · Raspberry Pi GPIO

---

## Getting started

### Run it

```bash
pip install -r requirements.txt
python src/app.py
```

Open http://127.0.0.1:5000, draw the pond zone in **ROI Editor**, then press **Start Detection**.

Settings such as the camera index, confidence, dwell time and GPIO pin live in `config/config.yaml` and can be edited from the **Config Editor** page.
