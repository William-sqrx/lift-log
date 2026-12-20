"""Round 2 prompts ("lift first"). Every prompt the round-2 method sends, in one place.

The method asks about visible facts, not step names: is a module hanging from the crane,
where is the hook, is the lifting frame on a module, has the frame come free, has the
empty hook finished coming back. Lift start and end are located by narrowing a time
window until the pictures are 1 s apart.
"""

from .prompts import SITE_INTRO, SITE_PROMPT, SITE_SCHEMA  # noqa: F401  (site stage unchanged)

YNU = ["yes", "no", "unsure"]

SCAN_PROMPT = SITE_INTRO + """

{site}

Below are reduced whole-frame pictures from {t0} s to {t1} s, one every {step} seconds, each labelled with its time. They are only for finding where lifts happen; small details may not be visible.

For every picture, report three facts you can see:
- module_hanging: is a module (a room-sized box) hanging from the crane, clear of the truck, the ground and the building? ("yes" also when it hangs still for a long time.)
- hook_place: where is the crane's hook / lifting frame: over the pick-up area ("pickup"), over the installation area ("install"), on the way between them ("between"), or you cannot tell ("unsure").
- frame_on_module: is the lifting frame down on top of a module (resting on it or attached to it, with or without workers on it), rather than hanging free above everything? ("yes" also while the module hangs from it.)
Answer "unsure" when a fact cannot be seen. Answer for every time listed, in order.
"""

SCAN_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["frames", "notes"],
    "properties": {
        "frames": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["t", "module_hanging", "hook_place", "frame_on_module"],
            "properties": {"t": {"type": "integer"},
                           "module_hanging": {"type": "string", "enum": YNU},
                           "hook_place": {"type": "string", "enum": ["pickup", "install", "between", "unsure"]},
                           "frame_on_module": {"type": "string", "enum": YNU}}}},
        "notes": {"type": "string"},
    },
}

# The fact asked at each kind of moment. It is false before the moment and true after it.
FACTS = {
    "start": ("Has the work on the next module begun? Answer yes once the crane's lifting frame has been "
              "lowered down onto a module at the pick-up area (resting on it, or workers are attaching it), "
              "and also yes if a module is already hanging from it. Answer no while the frame still hangs "
              "free above everything or is still on its way there."),
    "liftoff": ("Has the module been lifted off? Answer yes once the module hangs clear of the truck or the "
                "ground (a visible gap below it), no while it still sits on the truck or the ground."),
    "placed": ("Has the module reached its final place? Answer yes once it has been brought down to the "
               "height where it is set: touching or about to touch the structure or foundation it goes on. "
               "Answer no while it is still being carried or lowered from higher up."),
    "release": ("Has the lifting frame come free of the installed module? Answer yes once the frame has been "
                "lifted off the installed module and is moving away from it (or is gone), no while the frame is "
                "still on or attached to that module, even if nothing moves for minutes."),
    "back": ("Has the empty hook finished coming back? Answer yes once the empty hook / frame has stopped "
             "moving after coming back from the installation area, or is already being lowered onto the "
             "next module. Answer no while it is still travelling back. Compare each picture with the one "
             "before it to judge movement."),
}

NARROW_PROMPT = SITE_INTRO + """

{site}

The pictures below cover {t0} s to {t1} s, one every {step} seconds (times as labelled). Each is a close-up at camera resolution of the part of the picture where this happens{wide_note}. The first picture is from before the moment and the last is from after it, as far as an earlier look could tell; that may be wrong.

{fact}

Answer the question for every picture, in order: "yes", "no", or "unsure" if it cannot be seen. Judge each picture by what it shows, using its neighbours to see movement. In evidence, say what you saw at the change.{repeat_note}
"""

NARROW_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["answers", "evidence"],
    "properties": {
        "answers": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["t", "fact"],
            "properties": {"t": {"type": "integer"}, "fact": {"type": "string", "enum": YNU}}}},
        "evidence": {"type": "string"},
    },
}

REPEAT_NOTE = " (This is an independent second reading of the same pictures.)"
