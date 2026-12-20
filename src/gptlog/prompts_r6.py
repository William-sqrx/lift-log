"""Round 6 prompts: the lift start is asked as "a worker is on top of the module being picked
up, or at its corners attaching slings", over close-ups of that module. Rounds 1-5 prompts are
unchanged; the strip wording is round 5's (prompts_r5.STRIP_PROMPT)."""

from .prompts import SITE_INTRO

BOX_PROMPT = SITE_INTRO + """

{site}

Picture 1 (t = {t1} s) and picture 2 (t = {t2} s) show the pick-up area of this recording, the same view, {w} x {h} pixels each. Between them a module is lifted off the truck or the ground by the crane: in picture 2 it hangs from the lifting frame or is rising.

Give the box around that module as it sits in picture 1, in picture 1's pixels (x0, y0 = top-left corner, x1, y1 = bottom-right corner; x to the right, y down), covering the whole module including its roof. Set module_visible to "no" if you cannot tell which module is lifted, "unsure" if the box is a rough guess. In evidence, say how you told which module it is.
"""

BOX_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["module_visible", "x0", "y0", "x1", "y1", "evidence"],
    "properties": {
        "module_visible": {"type": "string", "enum": ["yes", "no", "unsure"]},
        "x0": {"type": "integer"}, "y0": {"type": "integer"},
        "x1": {"type": "integer"}, "y1": {"type": "integer"},
        "evidence": {"type": "string"},
    },
}

START_WHERE = ("It is the module that is later lifted at this spot (the close-up is centred on it, with room "
               "above its roof and around its corners), at camera resolution, enlarged when the module is far away.")

START_FACT = ("Has hook-up of this module begun? Answer yes from the first picture in which a worker is on "
              "top of this module (standing, kneeling or climbing on its roof) or at its corners attaching "
              "slings or chains, with the module in its pick-up position; and yes for every later picture, "
              "including once the module hangs from the frame, even if the workers have stepped off. Answer no "
              "while nobody is on or at the module, or while the module is not yet in place (a truck still "
              "moving it in). The lifting frame may hang high above the module the whole time: that does not "
              "matter here; look for people on the module.")
