# RoadWatch

**Finds dangerous driving in fixed-camera video and writes a fact-checked report for each incident.**
Runs offline on a normal CPU, so footage can stay on site.

![Demo: vehicles tracked on a real road, with a bird's-eye map and incident feed](docs/images/demo.gif)

*Real street footage. The road size is estimated, so speeds are approximate, and the 60 km/h limit is
set for the demo. It is not the real limit on this road.*

## What it detects

![Each rule triggering on simulated vehicles](docs/images/rules.gif)

*Simulated vehicles, checked by the same detector code that runs on video.*

## Tested on dangerous and normal driving

![Ten scenarios, each showing whether it should alert](docs/images/scenarios.gif)

**A fix you can see:** measuring only inside the calibrated road zone cut alerts on this clip from 19 to 2.

![Before and after the road-zone check](docs/images/zone.gif)

**Bad conditions:** how many of the clean-video detections survive dark, rain, fog, blur and low resolution.

![Stress test results](docs/images/stress.jpg)

More in the [test gallery](docs/TESTS.md).

## How it works

![System design](docs/images/architecture.svg)

Two paths, because they run at different speeds. The **real-time path** turns each frame into vehicle
positions in metres and applies simple rules. The **report path** takes only the incidents and lets a
language model write them up in the background. If the model is slow, wrong or offline, detection carries
on and a plain template is used.

- [Architecture and design decisions](docs/ARCHITECTURE.md)
- [Test gallery](docs/TESTS.md)
- [Follow one car through the system](docs/WALKTHROUGH.md)

## Run it

```bash
pip install -r requirements.txt
python -m pytest

# detector weights (Apache-2.0) and the demo clip (MIT)
curl -LO https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
curl -Lo road.mp4 https://github.com/ahmetozlu/vehicle_counting_tensorflow/raw/master/input_video.mp4

python -m roadwatch.run --video road.mp4 --config configs/road_demo.json
```

You get `out/annotated.mp4`, `out/incidents.json` and a snapshot of each incident.

Reports use a template by default. To use a local open-weight model instead (Ollama shown):

```bash
ollama pull qwen2.5:3b
export ROADWATCH_LLM_URL=http://localhost:11434/v1
```

## Status

| | |
|---|---|
| Tests | 14 passing: every rule, ten scenarios, the pipeline, the agent's failure paths |
| Demo clip | 905 frames, 8 vehicles measured, no false wrong-way, lane-change or stopped alerts |
| Speed | 4.7 frames per second on a 2-core CPU, including drawing |
| Detection accuracy | Not measured yet. Needs hand-labelled footage |
| Speed accuracy | Not measured yet. Needs a camera with a measured road section |
| Language model | Agent tested with fake models only, not yet with a live one |

## Limits

- Speed is only as good as the calibration. In the demo, every car appears to slow down as it approaches,
  which is a sign that the estimated calibration is off.
- Fixed cameras only. Dark, rain and fog were only tested with artificial effects.
  Heavy traffic is untested.
- Not suitable for enforcement.

## Credits

Started from the speed estimation example in
[roboflow/supervision](https://github.com/roboflow/supervision) (MIT). The incident rules, camera
configuration, measurement checks, reporting agent, dashboard and tests were added here.
Full list in [NOTICE.md](NOTICE.md).
