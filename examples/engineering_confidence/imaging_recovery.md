# Scheduled-imaging design recovery

This example uses OEL's existing mission-scheduling and scheduled-resource
owners to recover a design after a delivery constraint is exposed. It varies
the SAT-A delivery deadline while retaining the produced-image and residual
storage requirements.

Run the complete public source chain, screen the fixed deadline candidates and
verify one fresh confirmation case with a new deadline.

```bash
python - <<'PY'
from examples.engineering_confidence.imaging_recovery import run_example
run_example("outputs/engineering-confidence/imaging-recovery")
PY
```

The run retains the source schedule, owner-generated scheduled-resource
evidence, recovery plan, screen, selection and confirmation records. Replay
checks content identities and artifact digests without rerunning the resource
owner.

The requirements are 90,000,000 delivered bytes and a nonnegative storage
margin. A candidate's storage limit is an explicit input to the recovery
record. The resource owner computes final storage. The recovery adapter
reports `storage_limit_bytes - final_storage_bytes` as a signed margin.

The baseline deadline is 100 s. Candidate deadlines are 90 s and 95 s. The
90 s case retains the image as undelivered storage. The 95 s candidate passes
the delivery and storage requirements for this fixed synthetic schedule and
is selected. A 95.01 s confirmation case is evaluated separately, so it is
not part of screening or selection.

This is a bounded synthetic schedule study. It does not qualify an imager,
ground link, spacecraft storage system or operational deadline. The selected
deadline is valid only for the retained schedule, resource model, history,
and declared acceptance limits.
