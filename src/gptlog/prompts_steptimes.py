"""Questions of the step-times layer (steptimes.py). Wording follows the dataset's definitions:
Lifting = hoisting the rigged module to its installation location; Positioning = adjusting the
module's position, seating it, and disconnecting the lifting frame; Returning = slewing boom and
hook back once the frame is disconnected; Idling = time in which no installation work is done."""

from .prompts import SITE_INTRO, STEPS_TEXT

MODULE_WHERE = ("It is centred on one module at the spot where it waited to be picked up, with room above its roof.")

SPOT_WHERE = ("It is centred on the spot where this module was finally set down, with room above and to the sides to see "
              "the load come in and the empty frame leave. The module itself may be hidden behind the building or the "
              "crane; then judge by the lifting frame, the hook block and the boom.")

LIFTOFF_FACT = ("Has this module begun to go up? Answer yes from the first picture in which you can see that the module, "
                "or one end or corner of it, has left its resting height: it stands higher than in the picture before, "
                "and higher again in the pictures after it. It need not be clear of the truck yet. Yes for every later "
                "picture. Answer no while the module rests at the same height, also while the crew is on it, the slings "
                "are being pulled tight, or only the lifting frame moves; a difference you can only suspect is a no. "
                "Compare its roof edge and floor edge with fixed things beside it, picture by picture.")

PLACED_FACT = ("Has this module arrived at its final spot, so that only fine work is left? The last picture shows the load "
               "(or the frame above it) at its final spot. Answer yes from the first picture in which the big movements "
               "are over: the load has been swung in and has come down close to its final height, and from here on it is "
               "only shifted, turned or lowered a little, lined up, seated, or disconnected. Yes for every later picture. "
               "Answer no while it is still travelling in, still coming down a long way, or hanging and waiting higher up "
               "or off to the side. Compare the position and height of the load, the frame and the hook block with the "
               "last picture.")

RELEASE_FACT = ("Has the empty lifting frame begun to leave? Answer yes from the first picture in which the frame or the "
                "hook block, no longer attached to the module, begins to rise or swing away and goes on doing so in the "
                "pictures after it. Yes for every later picture. Answer no while the frame is still attached, while "
                "workers are still taking the slings off, or while the frame hangs still above the module. Compare the "
                "height of the hook block and the frame with the picture before.")

BOX_PROMPT = SITE_INTRO + """

{site}

This picture was taken at {t} s. A module has just been brought to its final spot on the building and is being seated or disconnected from the crane. The picture is {w} x {h} pixels.

Give one box, in pixel coordinates of this picture, around what hangs from the crane there: the lifting frame with its slings and, as far as it can be seen, the module under it (leave out the hook block and the rope above). If the frame is hidden, answer "no" for visible and give your best guess. In evidence, say what you boxed.
"""
BOX_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["visible", "x0", "y0", "x1", "y1", "evidence"],
    "properties": {"visible": {"type": "string", "enum": ["yes", "no"]}, "x0": {"type": "integer"}, "y0": {"type": "integer"},
                   "x1": {"type": "integer"}, "y1": {"type": "integer"}, "evidence": {"type": "string"}},
}

ACTIVITY_PROMPT = SITE_INTRO + """

{site}

""" + STEPS_TEXT + """

For each time below there are two pictures: first a wide view of the crane's working area, then a close-up of the pick-up area. Times run from {t0} s to {t1} s. {edge}

For every time, say which step is under way at that moment. Look for work first; answer "idle" only when you can see that none of the four kinds of work is going on:
- "hooking": the lifting frame is at a module that stands on a truck or in the yard, and you can see a worker on or at that module connecting it, or the slings already attached to it. A frame that only hangs over a module with nobody at it is not hooking.
- "lifting": a module hangs from the crane and is being raised, carried, or held in the air on its way to its final spot.
- "positioning": a module is at its final spot and is being adjusted or seated, or the frame there is still attached to it or being disconnected. This can last many minutes with little movement.
- "returning": the empty frame has left an installed module and the crane is bringing it back: the boom's direction or the hook block's position differs clearly from the neighbouring pictures. A frame that only turns, sways or is lowered in one place is not returning.
- "idle": no installation work: the empty hook or frame hangs still, or is away, and nobody is connecting or seating a module.
- "not_sure": the pictures do not show which. Use this rather than a guess.
Also say whether a worker is on top of, at a corner of, or in a lift basket beside a module waiting in the pick-up area ("worker_on_module").
Compare each time with its neighbours. Answer for every time listed, in order. In notes, say what you saw at each change.
"""
EDGE_FIRST = "The first time is the first picture of a recording: work may already have been under way when it began. "
EDGE_LAST = "The last time is the last picture before the recording stops: work may have gone on after it. "

STATES = ["hooking", "lifting", "positioning", "returning", "idle", "not_sure"]
ACTIVITY_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["times", "notes"],
    "properties": {
        "times": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["t", "step", "worker_on_module"],
            "properties": {"t": {"type": "integer"}, "step": {"type": "string", "enum": STATES},
                           "worker_on_module": {"type": "string", "enum": ["yes", "no", "unsure"]}}}},
        "notes": {"type": "string"},
    },
}
