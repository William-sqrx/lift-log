The one site B run (20 Dec 03:45) was moved to results/final_frozen/exam_B/.
This folder is kept on purpose: scripts/final_exam.py --run-b refuses to run while it
exists, so the exam cannot be run a second time by accident. To check the run, use
scripts/rerun_exam_b.py (writes to results/_reproduce/ and compares).
