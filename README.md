# Copilot Context — Road Accident Cause Detection from CCTV

## What we are building

A system that takes CCTV footage of a road junction and explains **why accidents happen there** —
not just detecting that something happened, but naming the root cause:
- "A sharp bend here makes vehicles swerve."
- "Vehicles repeatedly clip this divider — its placement is dangerous."
- "This is a blind corner — a wall blocks the sightline."

**Input:** A video file from a fixed, pole-mounted CCTV camera at a road junction.
**Output:** A ranked, evidence-backed list of accident causes with supporting video clips.

**End user:** A traffic/road safety authority that will use this to decide where and how to fix
the road — re-design a bend, move a divider, add signage, improve sightlines.

This is NOT a simple object detection task. Detecting vehicles is only the first of five layers.
The product is the *explanation of the cause*, not a bounding box.

---

## Architecture — 5 layers (this is fixed, do not suggest collapsing into one model)

```
CCTV Video (fixed camera, pole-mounted, top-down/oblique view)
    │
    ▼
[L1] PERCEPTION        — detect vehicles + people per frame (boxes)
                         + map the static scene once per camera (road, divider, blind spots)
    ▼
[L2] TRACKING          — assign stable IDs across frames, build trajectories (x, y, speed, heading)
    ▼
[L3] EVENT DETECTION   — detect near-misses, hard brakes, swerves, divider contacts from trajectories
    ▼
[L4] AGGREGATION       — accumulate events over days/weeks into a spatial heatmap + ranked hotspots
    ▼
[L5] CAUSE ATTRIBUTION — spatial-join hotspots with static scene features → ranked cause findings
```

Each layer feeds the next. A single model cannot do this because:
- Detection models have no memory across frames (no trajectories, no swerves)
- They have no event concept (cannot say "a collision happened")
- They have no temporal aggregation (cannot say "14 incidents at this spot over 30 days")
- They have no causality (cannot say "this divider caused these swerves")

---

## Technology decisions (already made — do not re-open unless asked)

| Layer | Tool / Approach | Reason |
|-------|----------------|--------|
| L1 — Vehicle detection | YOLOv8 pretrained (COCO) or VisDrone pretrained | Top-down viewpoint; no training needed to start |
| L1 — Static scene mapping | Grounding DINO + SAM (zero-shot, text-prompted) | No training needed; run once per camera |
| L2 — Tracking | ByteTrack via Ultralytics `model.track()` | Off-the-shelf, no training, high accuracy |
| L3 — Events | Custom heuristics on trajectory data (Python) | No accident labels exist; near-miss proxy is standard |
| L4 — Aggregation | NumPy + DBSCAN (scikit-learn) | Simple spatial clustering, no ML needed |
| L5 — Attribution | Geometry + rule-based scoring (Python) | No pretrained model exists for this; it's unique logic |
| Storage | Parquet for trajectories, SQLite for events | Lightweight, no database server needed |
| Dashboard | Streamlit | Fast to build, sufficient for this use case |

**We are NOT training any models from scratch.** We use pretrained weights throughout.
**We are NOT fine-tuning** unless detection accuracy on actual CCTV footage is unacceptably poor.

---

## L1 — Perception detail

### Moving objects (per frame)
- Use `yolov8n.pt` (COCO pretrained) or a VisDrone pretrained checkpoint
- Classes we care about: `car`, `motorcycle`, `person`, `truck/bus`
- Run on every frame of the video
- Output: list of `{frame, class, bbox_xyxy, confidence}`

### Static scene (once per camera)
- Use **Grounding DINO** with text prompts: "road divider", "road barrier", "median", "wall", "building"
- Use **SAM** to get pixel masks from those detections
- Run on 5–10 sampled frames, average/consensus the masks
- Output: three binary numpy masks saved to disk: `road_mask.npy`, `divider_mask.npy`, `blocker_mask.npy`
- Also compute: road centerline from road_mask → curvature values → flag pixels where curvature > threshold as "sharp bend"
- These masks are **permanent per camera** — reused for all videos from that camera

---

## L2 — Tracking detail

- Activate ByteTrack via `model.track(source=video, tracker="bytetrack.yaml", persist=True, stream=True)`
- Export every detection with its track ID to a Parquet file
- Schema: `frame (int) | track_id (int) | class (int) | x (float) | y (float)`
- From this table, also derive: `speed` (Euclidean distance between frames), `heading` (arctan2 of dx/dy)
- This trajectory table is the input to all upper layers — it is the most important intermediate artifact

---

## L3 — Event detection detail

All events are detected from the trajectory Parquet file — no model inference at this stage.

Events to detect:
1. **Hard brake** — speed drops sharply (large negative acceleration) on one track
2. **Swerve** — heading changes abruptly (large delta in degrees) on one track
3. **Near-miss** — two tracks come within a pixel-distance threshold in the same frame
4. **Divider contact** — a track's (x, y) falls within the divider_mask region
5. **Sudden stop** — a track that had meaningful speed drops to ~0 and disappears (possible collision)

Each event is saved with: `{event_type, frame, track_id(s), x, y, timestamp}`
Also save a short video clip (±3 seconds around the event frame) as evidence.

---

## L4 — Aggregation detail

- Accumulate all event (x, y) locations onto a 2D grid matching the video frame size
- Apply Gaussian smoothing to produce a heatmap image
- Run DBSCAN on event coordinates to find spatial clusters = hotspots
- Each hotspot has: `{center_x, center_y, event_count, dominant_event_types, time_span}`
- Rank hotspots by event count

---

## L5 — Cause attribution detail

For each hotspot, do a spatial lookup against the static scene masks:
- hotspot center falls on `curvature > threshold` → cause candidate: **sharp bend**
- hotspot center falls on `divider_mask` → cause candidate: **dangerous divider placement**
- hotspot center falls on `blocker_mask` → cause candidate: **blind spot / sightline obstruction**
- Multiple causes can apply to one hotspot — rank by spatial overlap score

Final output format per hotspot:
```
Hotspot #1 — 23 events over 14 days
  Location: pixel (320, 410) — north bend area
  Event breakdown: 12 near-misses, 7 swerves, 4 hard brakes
  Likely causes (ranked):
    1. Sharp bend (curvature 0.043 at hotspot center)
    2. Divider edge within 30px of hotspot
  Evidence: 23 clips available
```

---

## Project file structure (target)

```
accident_analysis/
├── scene/                        # Per-camera static outputs (generated once)
│   ├── road_mask.npy
│   ├── divider_mask.npy
│   ├── blocker_mask.npy
│   └── curvature_map.npy
├── data/
│   ├── trajectories.parquet      # L2 output — one row per detection per frame
│   ├── events.db                 # L3 output — SQLite with all detected events
│   └── hotspots.json             # L4 output — ranked hotspot list
├── clips/                        # Short video evidence clips per event
├── src/
│   ├── scene_mapper.py           # L1 static — Grounding DINO + SAM pipeline
│   ├── detector_tracker.py       # L1+L2 — YOLO detection + ByteTrack
│   ├── event_detector.py         # L3 — heuristics on trajectory data
│   ├── aggregator.py             # L4 — heatmap + DBSCAN hotspots
│   ├── cause_attribution.py      # L5 — spatial join + scoring
│   └── dashboard.py              # Streamlit UI
└── main.py                       # Orchestrator — runs the full pipeline
```

---

## Key constraints and rules — always follow these

1. **Ask before writing full implementations.** Outline the approach first, confirm, then write code.
2. **One layer at a time.** Do not jump ahead. Finish and test L1 before touching L2.
3. **No model training** unless explicitly asked. Use pretrained weights only.
4. **No per-frame segmentation** on the moving video. Segmentation runs once per camera on sampled frames only.
5. **The trajectory Parquet is sacred** — every upper layer reads from it. Its schema must stay stable.
6. **GPU availability:** RTX 5060, 8GB VRAM. Always use `device = 0 if torch.cuda.is_available() else 'cpu'`. Never hardcode `device=0`.
7. **Do not use OneDrive paths** for any model weights or output files. Use local paths like `C:\ml\accident_analysis\`.
8. **Python 3.10**, Ultralytics YOLO, OpenCV, NumPy, SciPy, scikit-learn, Pandas, Streamlit.
9. **Every event must have an evidence clip** — a short video snippet saved alongside the event record.
10. **Human-in-the-loop** — the dashboard must show evidence clips for human verification before a cause is declared final.

---

## What to do when I give you a task

1. Identify which layer (L1–L5) the task belongs to
2. State what the input and output of that component will be
3. Check for any dependency on a previous layer's output
4. Outline the approach in 3–5 bullet points before writing any code
5. Wait for confirmation, then write the code

---

## Current starting point

- No code written yet
- No models trained
- We are starting from scratch using pretrained models only
- First task will be L1 — Static Scene Mapper (Grounding DINO + SAM)
  followed by L1+L2 — Detector + Tracker (YOLOv8 + ByteTrack)


To run on a completely different video, just change the --video path:
& "...\.venv\Scripts\python.exe" "...\src\pipeline.py" --video "C:\path\to\your\new_video.mp4" --output-dir "C:\path\to\output_folder"