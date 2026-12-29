# Follow one car through the system

This follows the red car, vehicle #0, in the demo clip. All numbers come from a real run.

![Vehicle 0 flagged for speeding](images/incident.jpg)

## 1. Pixels
In frame 60 the detector returns a box from (233, 135) to (290, 178). By frame 72 it is (258, 150) to
(359, 222). The box moved and grew, but pixels alone cannot give a speed: 10 pixels far away is many more
metres than 10 pixels close up.

## 2. Identity
The detector treats every frame as new. ByteTrack predicts where each car should be next and matches boxes
by overlap, so it can say this is still vehicle #0. It also matches low-confidence boxes in a second pass,
which helps when a car is partly hidden.

## 3. Metres
We take the bottom-centre of the box, because that is roughly where the car touches the road. The
homography, a 3x3 matrix worked out from four road points, turns it into a road position:

| Frame | Time | Across | Along |
|---|---|---|---|
| 60 | 2.50 s | 1.63 m | 1.06 m |
| 66 | 2.75 s | 1.55 m | 6.40 m |
| 72 | 3.00 s | 1.55 m | 10.53 m |

"Across" barely changes, so the car is holding its lane.

## 4. Speed
From frame 60 to 72 it covers 10.53 - 1.06 = 9.47 m in 0.50 s. That is 18.9 m/s, or **68.2 km/h**. The
code fits a line through all 13 points instead of using two, and gets **68.1 km/h**.

## 5. Decision
The demo limit is 60 km/h with 10% tolerance, so the line is 66 km/h. 68.1 is over it: incident. The car
is then marked as reported, so it does not alert again on every frame.

## 6. Report
The incident joins the queue. Triage rates it medium, because 68.1 is less than 1.3 times the limit. The
template writes:

> [MEDIUM] Speeding by vehicle #0 at 3.0 s in inbound lane, 68.1 km/h (limit kmh: 60).

## 7. Why you should doubt this number
Ten frames later the same car reads 48.8 km/h. Every car in the clip shows the same drop, so they are
probably not all braking. The road corners and size were estimated, and the error changes with distance.
Measuring four real points on the road is the fix.

---

# Questions to be ready for

**Why use the bottom of the box?** The homography is only valid for points on the road surface. The middle
of the box is above the road and would land too far away.

**What does a homography assume?** That the road is flat, the camera does not move, and lens distortion is
small.

**Why not ask a vision-language model to find incidents?** Too slow for every frame, hard to test, and it
cannot measure speed reliably. It could be useful for describing a snapshot after a rule fires.

**How do you stop the model making things up?** It gets only the incident facts, every number it writes is
checked against them, and there is a template to fall back on. The check has gaps, listed in the
architecture notes.

**How would you measure accuracy?** Label incidents by hand, then report precision (how many alerts were
real) and recall (how many real incidents were caught) for each rule. For speed, drive past at a known GPS
speed and report the average error.

**What breaks first in heavy traffic?** Tracking. Cars hide each other, IDs swap, and one car's history can
join another's.

**How would you make it faster?** Use a GPU or smaller model, detect every second frame and let the tracker
fill in, and crop to the road.

**What came from the original project?** The detect, track, project and measure-speed flow. Know exactly
what was added on top.

# Try these to understand it properly

1. In `_measurable` in `pipeline.py`, switch off the zone check, then the edge check, then both. Compare the
   alerts with the table in the architecture notes and explain why the zone matters more.
2. Set `window_s` to 0.2, then 1.0. Watch noise trade against delay.
3. Move one road corner by 20 pixels and see how much the speeds change.
4. Break the fact check: write a false sentence that passes it, then improve the check.
5. Add a rule of your own, such as following too closely. Write the test first.
