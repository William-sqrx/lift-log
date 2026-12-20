# Reading crane steps at full sharpness

You read recordings of a crane placing building modules, one picture a second, 3840 x 2160. For each window in
your task file, say which step is under way at every second of the window.

**The steps**
- `hooking`: connecting the lifting frame to a module that stands on a truck or on the ground. The frame is over or at
  the module and someone is on it, at its corners, or beside it in a lift basket, attaching slings; also the short time the crew
  needs to step clear and the slings are pulled tight. If nobody is at the module and nothing is being attached,
  it is not hooking.
- `lifting`: the crane has the module and is moving it to its place: raising it, carrying it, holding it in the air, bringing
  it in. A module that has been raised and is then put down on the way, still attached and with nobody unhooking it, is still lifting.
- `positioning`: the module has arrived: it has come close to its final place (within about a quarter of its own length, in
  height and sideways) and the big swing is over. It begins at that first arrival and lasts until the frame is disconnected, also
  while the module hangs almost still just above its place, is shifted a little, raised briefly to correct the fit, lined up or seated.
  A module held still far from its final place is still lifting.
- `returning`: the empty frame has left the installed module and the crane brings it back.
- `idle`: none of the above: the empty hook or frame hangs still or is away, and nobody is attaching or seating a module.
- `not_sure`: you looked closely and the pictures do not show it.

**How to look**
- Tool: `python3 -I look.py READER ...` in this folder, where READER is the name you were given (its first lines explain it). `overview` is reduced: use it only to find where the
  module, frame and people are. **Decide from `crop`, which is never shrunk.** Pick your own tight boxes: the whole module
  plus a margin where people stand. The boxes in the task are only a first hint and may be off; the module moves. Use 2 when
  people are small. In dark or backlit scenes look at the corners one by one before you say nobody is there.
- First go through the window in steps (about 12 to 20 times, closer together in short windows). Then narrow each change until
  you know it to about 5 to 10 seconds. Look at several neighbouring times before you decide; one picture can mislead.
- A window can hold any of the steps in any number and order. Do not assume a pattern.
- `cuts` in the task are places where the recording jumps: the scene may change there.

**Clues from a trained detector**
A detector trained on other sites (RF-DETR) measured the crane and the lifted module in every second. Use it as a second witness:
- `python -I clues.py READER chart VIDEO from to` draws the movement in a window and prints a short table. Run it first for every
  window: it shows when the module went up, when the big swing ended and how far it still was from its end position.
  It is not told the steps. Zoom the chart by giving a shorter range (distances are then measured from the end of that range).
- `python -I clues.py READER boxes VIDEO t1,t2,... x0,y0,x1,y1` shows sharp crops with its outlines (module orange, crane yellow).
- It can be wrong: it may lose the module, or follow a neighbouring one. When chart and pictures disagree, look at sharp crops
  and trust the pictures. It says nothing about whether somebody is attaching slings.

**Write** `answers/READER/VIDEO.json` (VIDEO as in the task): a list with one entry per window, in order:
`{"window": "A9-03", "segments": [[from, to, "step"], ...], "notes": "what you saw at each change, and what was hard to see"}`.
`to` is the first second of the next segment; the first `from` and last `to` are the window's own. No gaps, no overlaps.

**Rules**
- Open only files in this folder: this guide, your own task file, the tool, and the pictures it prints. Do not open, list or
  search the project folder or any other folder, and do not look for labels, scores or earlier answers. Do not open other readers' files.
- Judge only what you see. Change nothing except your own answer file. No network. Do not play video or sound.
- When done, check that the file covers every window, then reply in five lines or fewer: windows done, how many pictures you opened,
  which windows are weakest.
