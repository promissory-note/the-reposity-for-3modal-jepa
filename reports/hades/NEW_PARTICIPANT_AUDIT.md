# New Participant Audit: P18 / P32

- Date: 2026-12-13
- Downloaded: P18_01, P18_10, P32_02, P32_08 (md5 verified)
- Strict tri-modal windows: 28
- Sources: P18_01 15, P18_10 10, P32_02 3; P32_08 had no strict windows
- Test split only; no training on these participants

## Fixed model

```text
U 0.046810 / C 0.059029
temporal U 0.393842 / C 0.494167
target rank 11.23
```

Per-source:

```text
P18_01  U 0.0416 / C 0.0544
P18_10  U 0.0550 / C 0.0664
P32_02  U 0.0458 / C 0.0578
```

Fixed clearly beats temporal on these new participants.

## Short-lookback action candidate (3 seeds)

```text
seed42 U 0.048795 / C 0.054904
seed43 U 0.044419 / C 0.049721
seed44 U 0.048294 / C 0.057411
mean   U 0.047169 / C 0.054012
```

Comparison:

```text
fixed: U 0.046810 / C 0.059029
short: U 0.047169 / C 0.054012
```

- Action short improves centered on new participants;
- U is slightly worse than fixed;
- not a comprehensive win;
- do not promote based on this audit.

## Conclusions

1. The fixed model generalizes to two new participants.
2. Short-lookback action remains a centered-favoring candidate, not a clear overall winner.
3. New participants are only 28 strict windows; need more videos/windows for a stronger audit.
4. P32_08 downloaded but has no strict windows; can be removed if space is needed.

Artifacts:

```text
data/manifest/new_participants_audit.jsonl
data/manifest/action/new_participants_action_short_audit.jsonl
data/processed/cache/new_participants_video_windows.pt
reports/hades/new_participants_audit/
reports/hades/action_short_new_participants/
reports/hades/action_short_new_s43/
reports/hades/action_short_new_s44/
```

## Expanded audit (6 videos, 74 strict windows)

Added P18_03, P18_05, P32_05; P32_08 removed because it had no strict windows.

Fixed model:

```text
samples 74
U 0.046652 / C 0.058392
temporal U 0.392779 / C 0.485347
target rank 11.81
```

Short-lookback action, 3 seeds:

```text
seed42 U 0.048679 / C 0.056489
seed43 U 0.048926 / C 0.054387
seed44 U 0.055368 / C 0.062855
mean   U 0.050991 / C 0.057911
```

Conclusion:

- fixed remains better uncentered on new participants;
- action short is only slightly better centered;
- action candidate does not generalize its U gain to these new participants;
- do not promote.

## P18 as training participant (first attempt)

Train: 421 + P18 (488 total), P32 held-out; fixed architecture.

```text
old stage26 test 372:
  U 0.040835 / C 0.051852
  fixed baseline: 0.036891 / 0.050320

P32 held-out 7 windows:
  U 0.047681 / C 0.108877
```

Result: adding P18 as training data hurt old test and did not produce a clean
P32 gain. The P32 test sample is only 7 windows, so the centered result is noisy,
but the old-test regression is clear enough to reject this update.

Decision: P18 training update rejected. P18/P32 remain audit-only for now.

## Expanded audit v2 (13 videos, 118 strict windows)

Sources: P18_01/02/03/04/05/06/07/09/10, P32_02/03/05/10.

3-seed means:

```text
fixed: U 0.062404 / C 0.072400
short action: U 0.058592 / C 0.066316
```

Action improves both U and C on the expanded new-participant audit.

Per-source means:

```text
P18_01  fixed 0.0400/0.0478  action 0.0405/0.0469
P18_02  fixed 0.4216/0.4596  action 0.3906/0.4339
P18_03  fixed 0.0481/0.0556  action 0.0477/0.0550
P18_04  fixed 0.0373/0.0512  action 0.0368/0.0414
P18_05  fixed 0.0497/0.0608  action 0.0580/0.0649  (regression)
P18_06  fixed 0.0465/0.0520  action 0.0436/0.0483
P18_07  fixed 0.0656/0.0798  action 0.0577/0.0656
P18_09  fixed 0.4298/0.4877  action 0.2909/0.3232
P18_10  fixed 0.0611/0.0705  action 0.0600/0.0670
P32_02  fixed 0.0464/0.0514  action 0.0381/0.0459
P32_03  fixed 0.0443/0.0549  action 0.0471/0.0514
P32_05  fixed 0.0543/0.0605  action 0.0454/0.0584
P32_10  fixed 0.0509/0.0546  action 0.0465/0.0539
```

Action improves most sources, but P18_05 regresses and P18_02/P18_09 remain
hard/outlier sources. This is the first new-participant evidence that
short-lookback action generalizes.
