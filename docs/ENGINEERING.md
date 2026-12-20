# Engineering: what was tried, and what each design is good for

Three designs were built on the same footage: 8 cameras, 5 sites, 20.3 hours, 41 lifts, one picture a second. This page compares how they
work, how right they are, how fast they run and how they would scale. Measured figures and their sources are in
[results/engineering.json](../results/engineering.json).

![Three designs: trained pipeline, sequence model, VLM reader](img/designs.svg)

## Side by side

| | A. Trained pipeline | B. Sequence model | C. VLM reader |
|---|---|---|---|
| **Right step on site B, one minute allowed¹** | 45% | 68% | 89% on its first run, 99% now² |
| **Right step on site B, every second counts** | 32% | 49% | 66% on its first run, 86% now² |
| **Right step, every site held out in turn, strict** | – | 58% | – |
| **Lifts timed right on sites not trained on** | 0 of 5 | 11 of 28 | 1 of 5 |
| **After more work on the same videos** | – | – | 89% strict, 99% with a minute allowed and lifting + positioning as one. 26 of 28 lifts. Not a test |
| **Training needed** | 1,765 pictures with boxes, 55 min | Step labels for every second | None |
| **Speed, as measured** | About 9 pictures a second on a laptop | Not timed from end to end | 28 min for 5 hours of video |
| **Can it run live?** | Yes, 30 s behind | Not as built: it looks ahead | Not as built: it runs after recording |
| **Can it run on an edge device?** | The best fit. Not tried | Perhaps: its picture model is larger | No, it needs a network |
| **When it is wrong, can you see why?** | Yes: boxes and readable rules | Hard | Yes: the pictures it looked at, and its notes |

¹ Lifting and positioning counted as one. Always guessing "positioning" gets 58%, so A does worse than a plain guess here. This rule was chosen after the strict scores were known.
² "Now" means after the method was improved with the mistakes on these videos in view, site B included. Only the first run was a test.

The columns are not a clean race. B's design choices had seen every site, and its lift count covers all sites; A and C count site B only. With 5 lifts, 1 of 5 against 0 of 5 proves nothing. A and C also have a caveat each on how clean the test was:
see [DETAILS.md](DETAILS.md#result-on-site-b).

## A. Trained pipeline

**Idea.** Find the crane and the modules, work out which module is moving, and turn positions into steps.

**Design.** RF-DETR Nano, pretrained on COCO and fine-tuned for two classes at 384 px. A tracker follows the carried module. A small decision tree
names the step each second. Viterbi decoding then picks the most likely order of steps that is physically possible.

| Good | Bad |
|---|---|
| Cheap to run, with a fixed cost per picture | Finds the crane well (0.93 mAP) but modules less well (0.66) |
| Can run live and close to the camera | Loses a module once it stands against the building, where half of the time is spent |
| Every decision can be traced to a box and a rule | One wrong module poisons every step after it |

**What I learned.** Given perfect module boxes, the same rules time 25 of 28 lifts right. So the rules were fine. The weak link is knowing *which*
module matters, and better rules cannot fix that.

## B. Sequence model

**Idea.** Skip the boxes. Let a model learn what each step looks like over time.

**Design.** Each second becomes a list of numbers: movement, plus DINOv2 features of the whole picture and two moving crops. A small temporal
convolution network reads several minutes at once, then the same Viterbi step.

| Good | Bad |
|---|---|
| Needs no boxes, only step labels | 41 lifts is very little to learn from |
| Sees several minutes at once | Finds lifts that are not there (12 invented) |
| Nothing in it is written by hand for one site | Failed on site C: no lift timed right |

**What I learned.** A bigger picture model did not help: V-JEPA 2 gave 59%, DINOv2 58%, and movement alone 62%. The limit is the amount of labelled
footage, not the size of the model.

## C. VLM reader

**Idea.** Look the way a person would: skim the day, find the lifts, then look closely at the moments that matter.

**Design.** The reader is a vision-language model (VLM): Claude Opus 5.5, as it is, with no training. It skims sheets of pictures and marks where each lift starts and ends. It then goes through the steps in full-quality crops from the
3840 x 2160 originals, choosing for itself where to zoom. Code checks that no second is missing or counted twice. Answers are locked before
they are scored.

| Good | Bad |
|---|---|
| No training, so it can start on day one | Costs tokens for every hour of video |
| Understands context: a module put down on the way is still being lifted | Same picture, slightly different answer possible |
| Definitions change by editing a page of text | Needs a network, and pictures leave the site |

**How it got there**

| Attempt | What happened | What changed next |
|---|---|---|
| GPT-6.3, label every stretch, then refine | 83% of seconds right on one video, but 0 of 2 lifts | Find the lifts first, then the steps |
| VLM reader, lifts first, with the detector's crane box as a hint | 66% on the test site, 1 of 5 lifts | Ask two separate questions about the start: is the frame on the module, and are workers at it? |
| Same, with the new start rule and no detector | 26 of 28 lifts, 76% of seconds. Not a test | Read the moments inside each lift more closely |
| Closer look inside each lift | 83% of seconds. Not a test | Stop shrinking the pictures |
| Full-quality crops, clearer definitions | 89% of seconds. Not a test | Test on new footage |

**What I learned.** The first row is the useful warning: 83% of seconds right, and not one lift timed right. One score is never enough.

## Speed and cost

| | Measured | What it means for one camera-hour |
|---|---|---|
| RF-DETR Nano, whole job on an Apple laptop | About 9 pictures a second | 6.7 min of computing |
| VLM reader, test site, from start to finish | 28 min for 5.0 hours | 5.6 min, with one reader working at a time |
| VLM reader, sharp reading only (second pass) | 5 readers, 1.5 million tokens, 20.3 hours. The slowest took 17 min | About 73 thousand tokens |
| GPT-6.3, first attempt | 1.35 million tokens per hour of video | 1.35 million tokens |

The sharp-reading figure is the size of what each reader had in view. Repeated reads of it are not counted, so a bill would be higher. It is not
directly comparable with the GPT-6.3 figure, which counts everything sent.

## How it would scale

| Pressure | What breaks first | What I would do |
|---|---|---|
| **More cameras** | The VLM's cost grows with every hour. At 1 picture a second, the detector's speed would cover about 9 cameras on one laptop: arithmetic, not a load test | Run the detector all day, and the VLM only around lifts |
| **Site network** | The original pictures are about 0.7 GB per camera-hour | Keep them on the device, send only the crops that are needed |
| **More sites** | The trained detector meets modules it has never seen | Start with the VLM on day one; use its checked answers to train the small model |
| **Live use** | The VLM answers after the fact | Detector live within 30 s; the VLM's record a few minutes after each lift |
| **Trust over time** | Cameras move, seasons and crews change | A person checks one hour a week; agreement is tracked |

One thing I cannot tell from this data is how much the detector would save. The dataset's long waits were already cut out, so a real day has more
quiet time than these videos do.

## The design I would build next

![Proposed design: small model on the edge, a VLM for key moments, a person to check](img/target_design.svg)

No design wins everywhere. The detector is cheap and fast but does not understand the scene. The VLM understands it but is too costly to watch an
empty site. So the small model should watch, the VLM should judge, and a person should check.

**What would change my mind:** if a detector trained on a few hundred checked lifts gets close to the VLM on a new site, I would drop the VLM from the
daily path and keep it for new sites and odd cases.
