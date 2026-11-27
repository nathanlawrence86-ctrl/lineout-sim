# Lineout Sim import format (v1)

This is the file a coach's weekly lineouts arrive in. It is designed so the **Lineout Menu Builder**
can add an "Export to Lineout Sim" button later, but Lineout Sim does not depend on the builder:
any tool (or a hand-written file) that produces this format works.

The file says, for each call in the week's menu, **where and when the ball should arrive**.
Lineout Sim uses that as the target for each throw and scores the hooker against it.

## Example

```json
{
  "format": "lineout-sim/menu",
  "version": 1,
  "exported": "2026-11-28T10:00:00Z",
  "source": "Lineout Menu Builder",
  "team": { "name": "Demo XV" },
  "menu": { "name": "Week 7", "date": "2027-05-14" },
  "calls": [
    {
      "id": "c1",
      "code": "F",
      "name": "Front pod",
      "lineout_size": 5,
      "jumper": { "number": 5, "slot": "P4" },
      "catch": { "distance_m": 8.2, "height_m": 3.75, "side_m": 0.0 },
      "timing": { "movement_start_s": 0.8, "jumper_peak_s": 2.95 },
      "dummy": null
    },
    {
      "id": "c2",
      "code": "B",
      "name": "Back pod",
      "lineout_size": 5,
      "jumper": { "number": 5, "slot": "P4" },
      "catch": { "distance_m": 12.4, "height_m": 3.75, "side_m": 0.0 },
      "timing": { "movement_start_s": 0.8, "jumper_peak_s": 3.05 },
      "dummy": { "distance_m": 8.0, "peak_s": 2.6 }
    }
  ]
}
```

## Fields

| Field | Meaning |
| --- | --- |
| `format`, `version` | Always `"lineout-sim/menu"` and `1` for this version. |
| `calls[].code` | What the hooker hears or sees called. |
| `catch.distance_m` | How far down the line from the throwing mark the ball should be caught, in metres. |
| `catch.height_m` | Height of the jumper's hands at the peak of the lift (the top of the catch), in metres above the ground. |
| `catch.side_m` | Sideways offset from straight down the line; 0 for a normal throw. Positive is towards the hooker's right. |
| `timing.jumper_peak_s` | When the jumper reaches the top, in seconds from the start of the call. The ideal throw arrives then. |
| `timing.movement_start_s` | When the players start moving, in seconds from the start of the call (for display). |
| `dummy` | A dummy jump's distance and peak time, or `null`. |

## Rules

- Units are metres and seconds. Times are measured from the start of the call.
- A reader ignores fields it does not know, so later versions can add fields without breaking older readers.
- A change that alters a field's meaning gets a new `version`.
