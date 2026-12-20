"""Round 5 prompts: the start of a lift is asked over a strip of the same close-up at several
times, after reference pictures from practice videos that show where this dataset's labels put
the start of hook-up. Rounds 1-4 prompts are unchanged."""

from .prompts import SITE_INTRO

STRIP_PROMPT = SITE_INTRO + """

{site}

{reference}The pictures after the line "This recording:" show one close-up of this recording at the times labelled ({t0} s to {t1} s; earlier pictures come first).{consecutive} {where}

{fact}

Within these pictures the answer changes at most once, from "no" to "yes"; it may also be "yes" (or "no") in all of them. Answer for every picture of this recording (not the reference pictures), in order: "yes", "no", or "unsure" if it cannot be seen. Use the neighbouring pictures to see movement. In evidence, say what you saw at the change, or why there is none.
"""

START_WHERE = ("It is the spot where a module was later lifted off the truck or the ground, with room above "
               "it to see the lifting frame come down.")

CONSECUTIVE = (" These are consecutive frames, one per second, nothing skipped: compare each picture with "
               "the one before it to see the lifting frame, its chains and the workers move.")

END_WHERE = "It covers the installation area and the way back to the pick-up area."

START_FACT = ("Has hook-up of the module at this spot begun? Answer yes from the first moment both are true: "
              "(1) the lifting frame has come to rest at this module: it hangs still over it or sits on "
              "it, no longer swinging in or being lowered; and (2) workers are at this module working for the "
              "lift: on its roof or at its corners, taking off a cover, reaching for the frame or its chains. "
              "Yes for every later picture, including once the module hangs from the frame. Answer no while "
              "the frame is away, swinging in or still being lowered, or while it only hangs there with nobody "
              "working on the module.")

REFERENCE_INTRO = ("Reference pictures from other recordings of this dataset (not this one), showing where "
                   "the people who labelled these videos put the start of hook-up: the frame is at the module "
                   "and workers start on it. Each caption gives the answer for that picture under the labels "
                   "('yes' = hook-up begun) and its time from the labelled start. They are only a guide "
                   "to the convention.\n\n")
