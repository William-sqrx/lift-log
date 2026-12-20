"""Round 8 prompts: the lift start as two separate visible facts (the frame has settled over
the module; somebody is at work on the module), and a close-up scan of long stretches in which
the first scan found no lift. The strip wording is round 5's (prompts_r5.STRIP_PROMPT)."""

from .prompts import SITE_INTRO

FRAME_WHERE = ("It is the spot where a module was later picked up, with room above it and to its sides to see "
               "the lifting frame arrive.")

FRAME_FACT = ("Is the crane's empty lifting frame back over this spot and hanging still? Answer yes from the first "
              "picture in which the frame hangs over the module (or over the spot where the module will stand), or "
              "sits on it, and has stopped: it no longer travels in, no longer turns to line up and no longer comes "
              "down. Judge this by comparing its position, direction and height with the pictures next to it; "
              "swaying a little in place counts as still. Answer yes for every later picture too, even if the frame "
              "is lowered further afterwards, is hooked up, or lifts the module. Answer no while the frame is away "
              "or out of view, travelling, or turning or coming down on its arrival.")

WORKER_WHERE = ("It is the module that is later lifted at this spot (the close-up is centred on it, with room above "
                "its roof and around its corners), enlarged when the module is far away.")

WORKER_FACT = ("Is somebody at work on this module for the lift? Answer yes from the first picture in which a worker "
               "is on top of this module, at one of its corners, or at roof level in a lift basket right beside it, "
               "or in which the frame's slings or chains are already attached to the module's corners; and yes for "
               "every later picture, even if the workers have stepped off. Answer no while nobody is on or at the "
               "module (people only walking or standing on the ground nearby do not count), or while the module is "
               "not yet in place.")

GAP_PROMPT = SITE_INTRO + """

{site}

The pictures below show one close-up of the pick-up area from {t0} s to {t1} s, one every {step} seconds, each labelled with its time. An earlier look at small whole-frame pictures found no lift in this stretch. Some lifts are easy to miss: the module is raised only a little, or is put down again close by, for example so that the truck can drive out from under it.

For every picture, report two facts you can see:
- module_clear: is a module hanging from the lifting frame, clear of the truck and the ground (also by a small gap only, with ground or shadow visible under it, or with the truck gone from under it while it has not been set down)? Answer "no" while every module stands on a truck, on the ground or on the building.
- frame_attached: are the slings or chains of the lifting frame attached to a module here (running down to its roof corners)? Answer "no" when the frame hangs free above, is being moved away, or is not here.
Answer "unsure" when a fact cannot be seen. Compare each picture with the ones next to it. Answer for every time listed, in order. In notes, say when a module was raised, put down or let go of, if any was.
"""

YNU = ["yes", "no", "unsure"]
GAP_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["frames", "notes"],
    "properties": {
        "frames": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["t", "module_clear", "frame_attached"],
            "properties": {"t": {"type": "integer"}, "module_clear": {"type": "string", "enum": YNU},
                           "frame_attached": {"type": "string", "enum": YNU}}}},
        "notes": {"type": "string"},
    },
}

# moments of a lift found by the close-up scan (the module may be put down close to where it stood)
GAP_FACTS = {
    "g_liftoff": ("Has the module been raised? Answer yes once the module hangs clear of the truck or the ground it "
                  "stood on (also by a small gap only), no while it still stands on it."),
    "g_release": ("Has the lifting frame come free of the module it had raised? Answer yes once the slings or chains "
                  "are off the module and the frame is lifted away from it or is gone, no while the frame is still "
                  "attached to it, even if nothing moves for minutes."),
    "g_back": ("Has the empty frame finished moving away after coming free of the module? Answer yes once the empty "
               "hook / frame has stopped travelling, or is already being lowered onto the next module. Answer no "
               "while it is still attached or still travelling. Compare each picture with the one before it."),
}
