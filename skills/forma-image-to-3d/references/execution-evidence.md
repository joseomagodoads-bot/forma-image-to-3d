# Execution and integration evidence

| State | Minimum evidence |
| --- | --- |
| `planned` | Role, dependencies, intended producer and output file |
| `running` | Actual host task and worker identifier |
| `implemented` | Existing artifact, hash and completed work |
| `integrated` | Incorporated artifact and run, readback or render log |
| `reviewed` | Independent reviewer, inspected renders, findings and verdict |
| `not_applicable` | Subject-specific reason, such as an object without hair |

A brief documents intent. Count each actual host identifier once, even when the same worker handles multiple tasks. Record the coordinator's actual identity for coordinator work.

## Receipt

```json
{
  "job_id": "eyes",
  "status": "integrated",
  "host_agent_id": "replace-with-actual-producer",
  "task": "Model eyes, corneas and eyelids from portrait landmarks",
  "artifacts": ["components/eyes.py"],
  "integration_evidence": "evidence/build_eyes.json"
}
```

Use actual host identifiers and the correct job ID. The receipt command hashes current artifact bytes and snapshots prerequisite receipts. Record prerequisites first and log integration only after running it.

For a review include this additional field and set status to `reviewed`.

```json
{
  "review": {
    "reviewer_host_agent_id": "replace-with-actual-reviewer",
    "verdict": "revise",
    "findings": ["Outer eye corner is too low", "Cornea intersects lower lid"],
    "evidence": ["renders/eyes_closeup.png", "reviews/eyes_review.json"]
  }
}
```

Assign an independent reviewer. A `revise` verdict returns the job to implementation with a required correction. After a dependency changes, retest affected parts and record new integration. The validator detects changed files and snapshots but cannot authenticate external identities or judge artistic quality.

## Host capacity and logs

Three available worker slots require at least ten waves for 30 distinct workers. Report actual counts. If delegation is unavailable, declare `agent_mode` as `sequential_host`. Never invent receipts.

Log the local command, Python version, component sources, return codes, outputs and checks in JSON. Use actual project-relative paths even if the final filename changed from the brief. Exclude secrets, credential paths and unrelated data.
