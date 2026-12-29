# Test gallery

## 1. Should it alert, and should it stay quiet?

![Ten simulated scenarios with their results](images/scenarios.png)

The left column has mostly real dangers. The rest look similar but are normal driving. A system that alerts
on everything is useless, so staying quiet matters as much. All ten also run as automated tests.
Vehicles are simulated with 10 cm of position noise.

**Known gap:** hard braking gives no alert because there is no rule for it yet.

## 2. Before and after the road-zone check

![Same clip with and without the zone check](images/zone.gif)

Same video, same detections. Without the check, distant cars get impossible speeds because the
pixel-to-metre conversion is used outside the calibrated area. Over the whole clip, alerts drop from 19
to 2 and the highest speed from over 100,000 km/h to 68 km/h.

## 3. Bad conditions

![Detections in dark, rain, fog, blur and low resolution](images/stress.jpg)

| Condition | Clean-video detections still found |
|---|---|
| Heavy fog | 88% |
| Rain streaks and haze | 76% |
| Dark and noisy | 74% |
| Low resolution | 65% |
| Out of focus | 56% |

Measured on 151 frames and 782 vehicle detections, counting a match at 50% overlap or more. This is
**agreement with the clean run, not accuracy** against hand labels. The effects are artificial, so real
night or rain footage may be harder. In the frame shown, the losses are the small, distant cars.

## 4. Every vehicle measured

![The eight vehicles measured in the demo clip](images/vehicles.jpg)

The wide range of readings for each vehicle shows the calibration error: the road size is estimated, so
readings fall as a car approaches. Orange marks vehicles over the demo limit, which is not the real limit.

## Reproduce

```bash
python -m pytest
python scripts/scenario_gallery.py scenarios.png
python scripts/stress_test.py road.mp4 yolox_s.onnx stress.jpg
python scripts/zone_before_after.py road.mp4 configs/road_demo.json yolox_s.onnx compare.mp4 vehicles.jpg
```
