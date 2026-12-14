# TAV-JEPA Improvement Master Plan

- Date: 2026-12-13
- Current default: stage26 fixed 3-seed
- Candidates: action token (U), loop2 (C/parameter efficiency)
- HADES: paused; no P3/EGN

## Wave 1: Action

- [x] action token 3 seeds
- [x] action FiLM
- [x] action dropout 0.3 (rejected)
- [x] action dropout 0.1 1-seed (U best, C tradeoff)
- [x] short-lookback manifests
- [ ] short-lookback action 1-seed screen (running)
- [ ] action dropout 0.1 seeds 43/44
- [ ] participant-balanced action sampling
- Gate: U/C, stage32 centered, P17, 3 seeds

## Wave 2: Audio/Text + Target

- [x] modality ablation: audio/text ignored
- [x] equal target fusion 1/1/1 (rejected)
- [x] modality dropout 0.5 (rejected)
- [ ] audio target/encoder audit
- [ ] text target informativeness audit
- [ ] cross-modal prediction auxiliary
- [ ] delta target
- [ ] multi-horizon target
- Gate: drop audio/text must hurt; U/C must not regress

## Wave 3: LM

- [ ] diagnose Stage28 retrieval failure
- [ ] FiLM / cross-attention / retrieval-ranking
- [ ] no caption-loss-only changes
- Gate: top1 retrieval above chance and predicted > zero/unconditioned

## Wave 4: Long-horizon / Continual

- [ ] 250ms AR
- [ ] scheduled sampling
- [ ] residual AR
- [ ] real incoming data
- [ ] forgetting curve
- [ ] version registry / auto rollback
- Gate: centered AR passes; old audit no regression

## Wave 5: Data

- [ ] new participant (requires download/license approval)
- [ ] target-informative audit
- [ ] participant-disjoint train/audit/test
- Gate: new-participant held-out improvement

## Not doing

- HADES full search / EGN
- More predictor mutations
- target adaptive fusion without prior
- residual skip
- linear/motion condition
- same-participant window stacking
- caption loss increase

## Update 2026-12-13

- [x] short-lookback action 1-seed: positive screen
- [ ] short-lookback action 3 seeds (running)
- [x] participant-balanced sampler code added
- [ ] participant-balanced action screen

- [x] short-lookback action 3 seeds: new best candidate
  - stage26 U 0.034155 / C 0.049569
  - stage32 U 0.039567 / C 0.054439
  - pending independent audit / new participant

- [x] modality-balanced loss: negative
- [ ] cross-modal auxiliary prediction
- [ ] LM interface

- [x] expanded new-participant audit: short action better than fixed on U/C
- [ ] decide whether to promote short action as research default
- [ ] check action-label availability at inference (no ground-truth labels in deployment)
