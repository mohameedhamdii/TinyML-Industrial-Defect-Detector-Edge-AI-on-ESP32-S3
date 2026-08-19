# Hard Bug Writeup: <title>

One of these per genuinely hard bug hit during bring-up (plan §10, §11 --
this is meant to become interview material, not just a changelog entry).
See `hard_bug_writeup_tfmot_keras_conflict.md` for a filled-in example.
Worth writing up: anything where the fix wasn't obvious from the first
error message, where "it just works now" wouldn't explain *why* to anyone
else, or where you initially fixed the symptom before finding the real
cause.

## Symptom

What you observed. Exact error text/log lines if you have them -- future
you will not remember the wording, and the wording is often the clue.

## Root cause

What was *actually* wrong, and how you confirmed it (not just "probably
X" -- what test isolated it).

## Fix

What changed, and why the fix addresses the root cause rather than the
symptom.

## Why this was worth writing up

What would have gone wrong if you'd taken the fast workaround instead, or
what this generalizes to that's worth remembering next time.

## Takeaway for the interview answer (§10)

Two or three sentences, phrased the way you'd actually say it out loud.
