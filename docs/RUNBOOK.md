# Runbook: putting the lift log on a new site

For the person who takes this over. Short on purpose. It describes what exists today, and marks what does not.

## 1. Before you start: can this camera work?

Look at one day of video and answer these. One "no" is a risk to raise with the site before any work starts.

| Check | Why |
|---|---|
| Are the pick-up spot and the final place both in view? | Steps hidden behind a building cannot be read |
| Is the camera fixed, at high resolution (the test videos were 3840 x 2160)? | A worker can be very small in a wide picture |
| Is there low sun into the lens, or deep shade, at some hours? | People at the module disappear in dark scenes |
| Are there jumps or gaps in the recording? | A module can be on the truck in one second and in the air in the next |
| Have workers been told, and is there permission to process the footage? | It films people at work |

## 2. Agree on the words first

Sit with the site team and settle these on their own video **before** scoring anything. Most of the remaining
disagreement in this project comes from the first one.

- When does lifting become positioning: when the module first hovers over its place, or when someone starts guiding it?
- Is taking a cover net off already hooking up?
- If a module is put down on the way, still attached, is that still lifting?

Then let two people label the same hour without seeing each other's work. Their agreement is the bar for the system.

## 3. Run it

1. Make the pictures, mark some lifts by hand, and run the reader: [NEW_FOOTAGE.md](NEW_FOOTAGE.md).
2. The last part, the sharp reading, uses the guide and picture tool in [results/sharp/](../results/sharp/). Today
   `scripts/sharp_steps.py` is written for the eight videos of this dataset and needs a small change for a new one.
3. Lock the answers (the scripts store a hash) **before** comparing them with the labels.

It needs Claude agents in a Claude Code session. There is no service to start, and it is not live.

## 4. When something looks wrong

All of these happened in this project.

| What you see | Likely cause | What to do |
|---|---|---|
| "Waiting" while someone is clearly hooking up | The reader got a shrunken picture | Give it crops from the original picture, tight around the module |
| "Hooking up" with nobody there | Code filled the gap between two moments without looking | Ask about the whole stretch, not only its ends |
| One lift split in two, or a late start | The module was put down on the way and raised again | Check the pictures around the first raise |
| A lift with no believable start | The recording jumps | Look for jumps first; mark the start as not seen |
| The detector loses the module | It stands against the building, or is small | Trust the pictures; use the detector only as a hint |
| A very good step score but odd lift times | Half of all time is positioning, so it hides errors | Always read both scores |

## 5. Keep it honest after go-live (proposed, not built)

- Each week a person labels one hour without seeing the log. If agreement drops, stop trusting the log and look at why.
- Check again after anything that changes the picture: camera moved, new crane, new season, new type of module.
- Keep the pictures behind each recorded time, so anyone can check a lift in a few seconds.
