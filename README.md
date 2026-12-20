# Lift log

**A building-site camera already films every crane lift. Lift log turns that video into the answer a site manager needs: where did the crane's time go, and which lifts should we look at?**

### [▶ Open the live dashboard](https://william-sqrx.github.io/lift-log/)

[![The Lift log dashboard replaying a site recording: steps, lifts, and the minutes lost on slow lifts](docs/img/demo.gif)](https://william-sqrx.github.io/lift-log/)

<sub>The real dashboard on a real site recording, sped up: one lift, then the slowest one. [Sharper video](docs/img/demo.mp4) · [Still picture](docs/img/dashboard.png)</sub>

## What it is worth

On a site like this, building modules go up one at a time, and every one needs the crane. When a lift drags, the crew and the next truck can end up waiting too.

One look at the dashboard answers this, here for one recording of 5.7 hours:

| The manager asks | The dashboard answers |
|---|---|
| How many lifts were done? | **11 lifts** |
| How fast is this crane? | **22 minutes** for a typical lift, 1.9 lifts an hour |
| What is the bottleneck? | **Positioning**, 67% of the crane's time: fitting the module into its final place |
| Which lifts were slow? | **4 lifts**. The slowest took 48 minutes |
| How much time did that take? | **66 crane minutes** more than typical lifts would have |
| What did it cost? | Type in your crane's hourly cost, and it shows the amount |
| What do I do first? | Press *Watch the slowest lift* and see what held it up |
| Which crane needs attention? | Compare them side by side, and press one to open it |

![Compare cranes: lifts, lifts an hour, typical lift, where the time went and the bottleneck, per recording](docs/img/compare.png)

Different cranes have different problems: on most recordings it is positioning, but at B1 the crane mostly **waits**. That needs a different fix.

A person timing the first recording by hand gets 65 minutes instead of 66, so the finding holds up. Some slow lifts have good reasons, like wind or a
difficult fit. The log shows where to look; it does not promise a saving. The dataset leaves out long waits, so a full day would have fewer lifts an hour.

## The five steps it sees

![The five steps: waiting, hooking up, lifting, positioning, hook returning](docs/img/five_steps.svg)

## Does it work?

![99% of the lift time right on a typical lift, 18.5 seconds from a person's timing, measured on 20.3 hours of site video](docs/img/results.svg)

These are measured against a person's labels on all eight recordings. The method was improved on these same recordings, so a new site is the next real test.
The step-by-step scores, counted strictly and with an allowance, are in [the full results](docs/DETAILS.md#with-a-time-allowance).

## How it works

![Camera pictures, the VLM finds each lift, the VLM zooms in, code writes the log](docs/img/how_it_works.svg)

The reader is a vision-language model (VLM), here Claude Opus 5.5, used as it is, with no training. The boxes on the dashboard video come from [RF-DETR](https://github.com/roboflow/rf-detr), Roboflow's open-source model, fine-tuned here on cranes
and modules. The steps do not depend on them.

## Three designs, and why this one

![Three designs: trained pipeline, sequence model, VLM reader](docs/img/designs.svg)

| | A. Trained pipeline | B. Sequence model | C. VLM reader |
|---|---|---|---|
| Right step, on the test site¹ | 45% | 68% | **99%**² |
| Training needed | 1,765 pictures with boxes | A step label for every second | **None** |
| Speed, as measured | **About 9 pictures a second on a laptop** | Not timed | 28 min for 5 hours of video |
| Live on site? | **Yes, 30 s behind** | Not as built | Not as built |
| Scaling to many cameras | **Cheap, fixed cost** | Needs more labelled sites | Cost grows with every hour |
| Main weakness | Loses the module against the building | Too few lifts to learn from | Needs a network |

<sub>¹ The same rule for all three: site B, one minute allowed at each change, lifting and positioning counted as one. Always guessing "positioning" gets 58%.<br>
² After improving it with this site's mistakes in view. On its first run there, without having seen the site, it got 89%. [Strict scores](docs/ENGINEERING.md#side-by-side).</sub>

**My conclusion: use both.** A small detector on the site watches all day for little cost. The VLM looks only at the moments that matter. A person
checks one hour a week, and the mistakes become training data.

![Proposed design: small model on the edge, a VLM for key moments, a person to check](docs/img/target_design.svg)

Every attempt, with its trade-offs, speed, token use and scaling limits, is in [Engineering](docs/ENGINEERING.md).

## What broke, and what fixed it

| In the field | What I changed |
|---|---|
| The VLM said "waiting" while a worker was hooking up. It had been given a shrunken picture, so the worker was a blur | It gets full-quality pieces of the original picture, and chooses where to zoom in |
| "Hooking up" was logged with nobody there. Code had filled a gap without looking | The whole stretch is checked in pictures, not assumed |
| The detector found the crane well but lost modules standing against the building | The VLM reads the pictures directly, and does not depend on the detector |
| A good score could hide badly timed lifts | Two scores are always shown: right step, and right start and end |

The first two changes, with clearer definitions, took the strict step score from 83% to 89%. They were made together, so I cannot say how much each one gave.

## From this demo to a real site

This runs on **recorded** video. It has **not** run on a live camera, an edge device or a customer's site. This is how I would take it there:

| Phase | What happens | Done when |
|---|---|---|
| **1. Walk the site** | Check the view, light, network and permission to film. Ask the crane crew how they would describe each step | Everyone uses the same words for the five steps |
| **2. Prove it on their video** | Two people label the same hour. Run the log once on footage it has never seen | The log agrees with a person about as often as two people agree |
| **3. Run it next to the crane** | A small detector on an edge device notices movement and keeps pictures when the network drops. Only key moments go to the larger model | It runs for two weeks beside the team's own notes |
| **4. Hand it over** | Train the site team, set a weekly check by a person, leave the runbook | They run it and spot a bad day without me |

The [runbook](docs/RUNBOOK.md) already covers the camera check, the questions to settle first, and what to do when the log looks wrong.

**What I would take back to a product team**
- Small people in a 4K picture disappear when it is shrunk to fit a model. Choosing where to zoom mattered.
- This job needed labels on *time*, not only boxes on pictures.
- Measuring how often two people agree, before training anything, shows which mistakes are worth fixing.

## Try it

**Dashboard:** [open it in your browser](https://william-sqrx.github.io/lift-log/), with small videos of seven of the eight recordings. From a copy of this
repository, open `dashboard/index.html`; the full-size videos are too big to include, and [dashboard/README.md](dashboard/README.md) has the command that rebuilds them.

**Checks:** Python 3.11 with `requirements.txt`.

```bash
scripts/fetch_bundle.sh               # labels of the dataset, checksum-checked
python -I -m pytest -q                # tests
python -I scripts/step_scores.py      # the step score, from the locked answers
python -I scripts/rerun_exam_b.py     # re-run the trained pipeline on the test site and compare
```

No videos or graphics card are needed for these. The VLM reading itself cannot be re-run with one command: it was done by Claude
agents in a working session. Their guide, picture tool, answers and scores are in [results/sharp](results/sharp/).

## Read more

- [Engineering](docs/ENGINEERING.md): every attempt, speed, cost and scaling
- [Runbook](docs/RUNBOOK.md): putting it on a new site
- [Full method, scores and limits](docs/DETAILS.md): every number and what it is worth
- [Walkthrough](docs/WALKTHROUGH.md): every part in plain words
- [Dashboard](dashboard/README.md): the front page, the detailed replay and how the data gets there

## Credits

Footage: [MoCIV dataset](https://doi.org/10.5281/zenodo.24707712), Byungjoo Choi, CC BY 4.0; pictures here were made smaller, labelled and sped up.
It covers 5 sites, 8 cameras, 20.3 hours and 41 lifts, filmed in daylight. Only whole wide pictures are shown, with no close-ups of people.
Code: [MIT licence](LICENSE). Built with an AI coding assistant, Claude Code.
