# Marker calibration receipt

This receipt is required before arm B. It has not been measured. Record the
integrated runtime SHA, image digest, config hash and exact64 training task IDs
(or their immutable manifest and hash). Prove membership in the training split
and disjointness from validation/BFCL source-task IDs. Seed42 and sampled
responses are frozen across all three p candidates; no validation tuning.

For each p in0.03,0.10,0.30, record:

| Quantity | Required observation |
|---|---|
| Fixture |64 prompts, task-reward mean and nonzero standard deviation|
| Mechanism coverage |Eligible marker violations >0; located/total≥0.95|
| Gradient scale |Both task and marker gradient L2 norms, finite and nonzero; ratio≤0.25|
| Heavy responses |Maximum single-response marker count, p99 absolute token advantage after credit, per-response contribution check|
| Correctness |Valid completion/prefill/padding/masked controls receive zero marker credit; fallbacks counted separately|
| Repeatability |Same fixture/masks and separately measured gradients repeat within the preregistered numerical tolerance|

Choose the largest p passing every gate; freeze the selected p and receipt before
B. If the fixture is degenerate or no p qualifies, report B blocked. Never fill
missing measurements with defaults. The marker detector covers malformed
reasoning spans; it does not implement a general closure penalty. No per-response
charge cap is assumed. FTPO does not consume this token-credit channel; C remains
deferred.
