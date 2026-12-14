# MERT benchmark: rules fixed before any result

Written 2026-12-13, before MERT features were extracted or any model was fitted to them.

**Question.** How well do 68 hand-built features (CAMP) predict held-out fMRI responses, next to a
learned music representation of the same audio?

**MERT.** MERT-v1-95M (Li et al., ICLR 2024), revision 12af15f, used frozen: 13 layers of 768
numbers, 75 per second, averaged into the same 1.5 s bins. Each 15 s clip is processed alone, after
the same fades and loudness scaling as CAMP's input, resampled to 24 kHz.

**Same as CAMP.** Listeners, training and test clips, delays, training-set standardization,
clip-boundary nuisance, penalty grid, leave-one-run-out choice of penalty per voxel.

**Voxels.** Heschl's gyrus, planum temporale, planum polare and superior temporal gyrus, where the
noise ceiling is above 0.3. The ceiling uses only how repeatable a voxel is, so it favours neither
model. CAMP's own significant voxels would favour CAMP and are not used.

**Primary comparison.** One MERT layer per listener, the one with the best cross-validated score on
the training runs (mean over the voxels). Test: mean held-out R2 over the voxels, MERT minus CAMP
(the joint model already reported), averaged over five listeners, 95% interval from the same 4,000
resamples of the 60 test clips.
- interval above 0: MERT predicts better; below 0: CAMP predicts better; includes 0: no reliable difference.

**Secondary, descriptive.**
1. The same difference in Heschl's gyrus and in STG.
2. Every layer's held-out R2 in Heschl's gyrus and in STG.
3. A combined model (one penalty for CAMP's features, one for MERT's): what each adds to the other.

**Checks.** MERT's weights load with nothing missing or left over; refitting CAMP's acoustic model
through this code reproduces the stored R2; MERT features with clips shuffled must predict about zero.
All results are reported whichever way they come out.
