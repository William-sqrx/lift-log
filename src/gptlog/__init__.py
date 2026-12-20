"""Lift log from a site camera using only a general video model (GPT-6.3 Astra).

No trained detector and no trained recogniser: every step label comes from the model's
answers to questions about frames. The lift rules and the scoring are the dataset
author's (imported read-only from liftlog).
"""
