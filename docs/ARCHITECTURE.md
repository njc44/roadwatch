# Architecture

![System design](images/architecture.svg)

## The main idea

Video is messy, so get out of pixels as early as possible. Once each car is just *(time, metres across,
metres along)*, dangerous driving becomes a few lines of arithmetic that can be tested without a camera.

| Stage | File | In | Out |
|---|---|---|---|
| Detect | `detector.py` | frame | boxes in pixels |
| Track | ByteTrack | boxes | boxes with a stable ID |
| Project | `geometry.py` | bottom-centre of each box | position in metres |
| Trust check | `pipeline.py` | position and box | position, or "not measurable" |
| Rules | `events.py` | positions over time | incidents |
| Report | `worker.py`, `report.py` | incident | severity and text |
| Show | `render.py` | everything | annotated video |

## Decisions and trade-offs

**Rules, not a trained incident model.** There is very little labelled data for wrong-way driving, and an
operator must be able to see why an alert fired. The cost is that thresholds need tuning for each road.

**Four-point homography, not full 3D calibration.** Four known road points are enough if the road is flat.
On a hill or a bend, distances drift.

**Least-squares speed, not last point minus first.** Boxes jitter by a few pixels. Fitting a line through
every point in the window spreads that error out. The cost is a delay of about half a second.

**Positions outside the measured zone are rejected.** The homography is only reliable between the four
calibrated points. Beyond them it extrapolates, and near the horizon a one-pixel wobble becomes many
metres. Boxes cut off by the frame edge are also rejected, because their bottom no longer shows where the
tyres are. Alerts on the demo clip:

| Zone check | Edge check | Alerts | False wrong-way | Highest speed |
|---|---|---|---|---|
| off | off | 19 | 2 | over 100,000 km/h |
| off | on | 18 | 2 | over 100,000 km/h |
| on | off | 2 | 0 | 68 km/h |
| on | on | 2 | 0 | 68 km/h |

The zone check does nearly all the work here. The edge check changes nothing once the zone is on, because
this zone stops short of the frame edge. It stays as a safeguard for cameras whose zone reaches the edge.

**The language model is outside the video loop.** A reply can take seconds and a frame has milliseconds.
Incidents go into a queue, so detection never waits.

**The language model writes, it does not decide.** Rules choose what counts as an incident and how severe
it is. The model only words it.

## The reporting agent

```mermaid
stateDiagram-v2
    [*] --> Triage
    Triage --> Write: model configured
    Triage --> Template: no model
    Write --> Check
    Check --> Done: every number is in the data
    Check --> Write: failed, first attempt
    Check --> Template: failed twice, or model offline
    Template --> Done
    Done --> [*]
```

The check compares every number in the text with the incident data. It catches invented speeds and times.
It does not catch a wrong word, or a real number used in the wrong place.

## What happens when things fail

| Failure | Result |
|---|---|
| Model offline or slow | Template report. Video is unaffected |
| Model invents a number | Rejected, retried once, then template |
| Car hidden for a moment | Tracker keeps the ID for a short time |
| Car hidden for longer | New ID, so its history restarts and it could alert twice |
| Bad calibration | Wrong speeds. Nothing detects this automatically yet |
| Process crash | Queued incidents are lost. There is no storage yet |

## Taking it to production (not built)

```mermaid
flowchart LR
    C1[Camera 1] --> E1[Edge box: real-time path]
    C2[Camera N] --> E2[Edge box: real-time path]
    E1 --> Q[(Message queue)]
    E2 --> Q
    Q --> R[Report workers and local model]
    R --> D[(Incident database)]
    D --> U[Control room screen]
    U -->|confirm or reject| D
```

The split already follows the two paths in the code. Video stays beside the camera and only small incident
messages travel. Report workers scale separately because incidents are rare. The step that matters most is
the operator's confirm or reject, because it produces the labels needed to measure and tune the rules.
