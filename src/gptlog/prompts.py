"""Every prompt the GPT-only lift log sends, in one place (quoted in full in docs/GPT_ONLY.md).

Nothing here depends on the video being processed except the timestamps, the frame
pictures and the model's own earlier answers about the same video (site description).
"""

STEP_NAMES = ["Idling", "Hooking", "Lifting", "Positioning", "Returning"]

SITE_INTRO = (
    "These pictures come from a fixed camera on a construction site where a crane installs "
    "prefabricated building modules (modular construction: whole room-sized boxes are brought in, "
    "usually on trucks, and lifted into place one by one). The camera takes one picture per second.")

STEPS_TEXT = """The five steps of the installation work:
- Idling: no installation work is being done (for example breaks, or waiting for a module to arrive).
- Hooking: the crew connects the crane's lifting frame to a module that is sitting on a truck or in the yard.
- Lifting: the crane hoists the rigged module up and moves it to where it will be installed.
- Positioning: the module's position is adjusted, it is set down in its final place, and the lifting frame is disconnected from it.
- Returning: once the lifting frame is disconnected, the crane swings its boom and brings the hook (and lifting frame) back for the next module.
A lift normally goes Hooking, then Lifting, then Positioning, then Returning. Idling can happen between lifts and sometimes inside a lift."""

# ---------------------------------------------------------------- stage 1: the site

SITE_PROMPT = SITE_INTRO + """

Here are {n} whole-frame pictures taken at different times of the same recording (times are seconds from the start). They are reduced in size, for orientation only.

Describe the site so that later questions can zoom in on the right places. Give boxes as [x0, y0, x1, y1] on a 0-1000 scale of the picture width and height (0,0 is the top left corner).
- pickup_zone: where modules wait (on a truck or in the yard) while the crew connects the lifting frame. Include the module, the lifting frame when it is there, and the space where the workers stand.
- install_zone: where modules are set down on the building or foundation. Include the final position of the module, the space just above it, and the workers there.
If you are unsure, make the box larger rather than smaller. If you cannot see a module waiting or being installed in any picture, give your best guess from where the crane hook goes.
"""

SITE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["camera_view", "crane", "pickup_zone", "install_zone", "notes"],
    "properties": {
        "camera_view": {"type": "string"},
        "crane": {"type": "string"},
        "pickup_zone": {"type": "object", "additionalProperties": False, "required": ["box", "description"],
                        "properties": {"box": {"type": "array", "items": {"type": "number"}},
                                       "description": {"type": "string"}}},
        "install_zone": {"type": "object", "additionalProperties": False, "required": ["box", "description"],
                         "properties": {"box": {"type": "array", "items": {"type": "number"}},
                                        "description": {"type": "string"}}},
        "notes": {"type": "string"},
    },
}

# ---------------------------------------------------------------- stage 2: coarse labels

COARSE_PROMPT = SITE_INTRO + """

{site}

""" + STEPS_TEXT + """

Below are whole-frame pictures from {t0} s to {t1} s, one every {step} seconds, each labelled with its time. They are reduced in size; the crane, the hook and a module hanging from it are usually still visible. {gap_note}

For every picture, say which step is happening at that moment. Once the hook is back and the crane has stopped, waiting time is Idling, even if the hook hangs above the next module; Hooking starts when the lifting frame is lowered onto the module and the workers attach it. Use the whole sequence: what happens before and after a picture tells you what is going on in it (for example, a module that later hangs from the hook was being hooked before it left the ground; a hook travelling back with nothing on it after a module was set down is Returning). Answer for every time listed, in order.
"""

COARSE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["labels", "notes"],
    "properties": {
        "labels": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["t", "step"],
            "properties": {"t": {"type": "integer"}, "step": {"type": "string", "enum": STEP_NAMES}}}},
        "notes": {"type": "string"},
    },
}

# ---------------------------------------------------------------- stage 3a: where to look

FOCUS_PROMPT = SITE_INTRO + """

{site}

Here are {n} reduced whole-frame pictures from {t0} s to {t1} s. Around this time the work changes from the step "{a}" to the step "{b}" ({event}).

Give one box, on a 0-1000 scale of the picture width and height as [x0, y0, x1, y1], that contains where this change can be seen in all these pictures: the module involved, the lifting frame or hook, and the workers next to them. Keep it as tight as you can while still containing them in every picture.
"""

FOCUS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["box", "what"],
    "properties": {"box": {"type": "array", "items": {"type": "number"}}, "what": {"type": "string"}},
}

# ---------------------------------------------------------------- stage 3b: one boundary

# What to look for at each kind of boundary (the moment the new step begins).
EVENTS = {
    "Hooking": ("hooking begins: the lifting frame has been lowered onto the module (it rests on or right at the "
                "module's top) and the workers start attaching it. Bringing the hook and frame over to the module, "
                "or holding it above the module while waiting, is not Hooking yet"),
    "Lifting": "the rigged module is hoisted: it leaves the truck or the ground",
    "Positioning": ("the module has been brought down to its final place: it is at the height where it will be set, "
                    "touching or about to touch the structure or foundation, and the final adjustments begin. "
                    "Moving and lowering the module towards that place is still Lifting"),
    "Returning": "the lifting frame has been disconnected from the installed module and the crane starts bringing the hook back",
    "Idling": ("installation work stops: the crane and hook stand still and nobody is working on a module "
               "(this includes waiting with the hook already back above the next module)"),
}

BOUNDARY_PROMPT = SITE_INTRO + """

{site}

""" + STEPS_TEXT + """

The pictures below cover {t0} s to {t1} s, one every {step} seconds. For each time there is a close-up at full camera resolution of {zone_name}, and every few pictures a reduced whole frame for orientation. {gap_note}

At the start of this stretch the work is most likely in the step "{a}". Later it is most likely in the step "{b}".
Question: at which second does "{b}" begin, that is, when does {event}?

Answer with the time of the first picture in which "{b}" has begun. If "{b}" has already begun in the first picture, answer "before_window". If it has not begun by the last picture, answer "after_window". If you see no change from "{a}" to "{b}" at all, answer "no_change". Give the second only for "in_window" (otherwise -1).
"""

BOUNDARY_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["answer", "second", "evidence"],
    "properties": {
        "answer": {"type": "string", "enum": ["in_window", "before_window", "after_window", "no_change"]},
        "second": {"type": "integer"},
        "evidence": {"type": "string"},
    },
}

REFERENCE_TEXT = """For comparison, here is a picture from earlier, at t = {t} s, when the work was clearly in the step "{a}" (a reduced whole frame and the same close-up)."""

EXAMPLE_INTRO = """First, a worked example from a different construction site, so you can see where the person who labelled these videos puts this boundary. The example pictures are shown the same way. In the example, "{b}" begins at {answer} s (the step before it was "{a}"). The example is only to show the convention; its site, crane and timing have nothing to do with the question that follows."""
