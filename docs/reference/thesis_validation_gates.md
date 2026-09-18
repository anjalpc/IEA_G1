# Thesis Validation Gates

## Phase 8: physical asset validation

Status: OPEN

Still required:

- complete link-by-link mass report;
- center of mass report;
- inertia tensor report;
- mode_machine 5 asset verification;
- BrainCo hand mass, inertia and collision representation;
- payload-aware physical model verification.

Phase 8 must not be marked complete until these are recorded.

## Phase 9: stair geometry and contact validation

Status: OPEN

Still required:

- stair collision-edge probes;
- tread collision verification;
- riser collision verification;
- top-platform collision verification;
- foot-to-edge contact probes;
- foot-to-tread contact probes;
- collision gap and overlap checks;
- check for exploitable contact geometry.

Phase 9 must not be marked complete until these probes are recorded.

## Phase 10: deterministic stair smoke test

Status: PASS

Canonical successful evidence:

- Project commit:
  `15dd7989597b7078fcb139d2c54feb69948058af`
- Task:
  `Unitree-IEA-G1-29dof-Stairs-v0`
- Actions: 29
- Policy observations: 667
- Critic observations: 682
- Proprioception history: 5 frames
- Height scan history: 1 frame
- Curriculum terms: 0
- Environments: 32
- PPO iterations: 1
- Timesteps: 768
- Seed: 42
- Evidence:
  `/home/ubuntu/workspace/artifacts/phase10_deterministic_smoke/20260917_131639`

This validates the runtime/configuration pipeline only.
It does not demonstrate stair-climbing performance.

## Phase 11: checkpoint-linked visual evaluation

Status: IN PROGRESS

Required:

- fixed side view;
- fixed front view;
- fixed approach view;
- fixed foot/contact view;
- slow-motion contact video;
- explicit checkpoint SHA256;
- explicit project commit;
- explicit Unitree integration commit;
- hash of the dirty mode-5 integration diff;
- seed;
- video length;
- camera coordinates;
- artifact SHA256 manifest;
- manual visual validation of every camera.

The current one-iteration Phase 10 checkpoint is used only to validate
the evaluator and recording pipeline.

It must not be interpreted as a trained stair-climbing policy.

## Phase 12: episode-level evaluation and conclusions

Status: BLOCKED

Before thesis-level performance conclusions, every evaluated outcome must
connect to a real simulation episode.

Required fields include:

- episode ID;
- run ID;
- checkpoint SHA256;
- project commit;
- seed;
- environment configuration;
- success or failure outcome;
- maximum stair reached;
- progress along staircase;
- termination reason;
- contact events;
- episode duration;
- relevant reward terms;
- video or recording reference.

Aggregate training reward alone is not sufficient evidence of
stair-climbing success.
