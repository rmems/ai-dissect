# Merge queue

Keep queue requests on hold until the [configuration](../.mergify.yml) is
on `main` and its hold behavior has been verified. Before activation, verify
branch protections, the `mergify-ready` label, and collection-only Test
Engine settings with retries and quarantine off. Repository settings changes
require separate owner authorization.

The proposed queue is locked. Its shared conditions require both `base=main`
and `base!=main`. Every PR therefore fails admission, merge, queue and requeue,
even with the owner command, opt-in label and all checks green. A commit status
named `ai-dissect/reviewed-head` cannot unlock it. Qlty has published
[commit statuses on #91](https://api.github.com/repos/rmems/ai-dissect/commits/40ae638e52a12af029b78b974b2cc8931cfce9d5/statuses).

## Evidence required to lift the lock

In a separate reviewed configuration change, replace only `base!=main` with
a check from a verified owner-controlled GitHub App. Record its actual app
identity, check name and authorized publishing path. A publisher pin alone
does not distinguish two PRs that share a head commit. Verify that evidence
is authoritative for this repository, PR number, head SHA and base ref/SHA
at both admission and merge, including when two open PRs share a commit.
Keep the lock if Mergify can consume one PR's result for another.

Replay the candidate with an approved review for the matching PR, head and
base. It should allow the owner's request only with every other gate met.
Change the publisher, PR number, head, base ref and base SHA one at a time.
Each mismatch must hold, as must a revoked review or a rerun still pending.
Require evidence for these cases before enabling the queue.

To verify the current lock offline, run this from the checkout using Python
with PyYAML installed.

```python
from pathlib import Path
import yaml

config = yaml.safe_load(Path(".mergify.yml").read_text(encoding="utf-8"))
rule, = config["queue_rules"]
conditions = rule["queue_conditions"]
assert "base=main" in conditions
assert "base!=main" in conditions
assert rule["merge_conditions"] == conditions
for command in ("queue", "requeue"):
    assert {"and": conditions} in config["commands_restrictions"][command]["conditions"]
```

## Qualify a pull request after activation

1. Record the PR number, head SHA and current `main` SHA. Confirm the branch
   contains that base and all stack predecessors have landed. After a retarget,
   refresh the head and run CI against the new base.
2. Verify the named checks on that head. The [CI workflow](../.github/workflows/ci.yml)
   runs Rust, MSRV and Coverage on every PR. The Sentry release job must skip.
   Coverage generation must pass even when the optional Codecov upload does
   not produce a patch check. For an absent patch check, inspect the upload
   log and record why absence is expected under the repository's Codecov
   settings. An unexplained missing result or an unsuccessful patch check
   holds the PR.
3. Open the Qlty analysis. Verify `qltysh[bot]` published `qlty check` and
   there are zero blocking issues. [PR #91](https://github.com/rmems/ai-dissect/pull/91/checks)
   reported success with two blocking issues. Only a pending `qlty usage`
   warning from Qlty about analysis minutes is exempt. Verify whether Qlty
   formatting is enabled for this repository and diff. If enabled, require
   its report on the head. Whenever `qlty fmt` appears, it must pass.
   Require all other applicable analysis results to pass. A missing required
   review or security scan, a quota block or an unresolved finding holds the PR.
4. Read the findings from both Aikido publishers, Codacy, Blocks, Kilo,
   CodeRabbit, cubic, Sourcery, Amazon Q and Vortex. Link completed reviews
   from CodeAnt, Greptile and Codex (code and security) to the same SHA.
   The [Blocks check on #92](https://github.com/rmems/ai-dissect/runs/163512302142)
   succeeded while reporting a blocker. A neutral Vortex result requires
   evidence of a completed manual Vortex review on the head. Rate limits,
   line limits, skipped reviews and a deprecation notice do not qualify.
   Replacing a required service needs owner approval and a verified
   successor before changing the gates. [Amazon Q support ends January 30,
   2027](https://docs.aws.amazon.com/en_en/amazonq/latest/qdeveloper-ug/amazon-q-for-github.html).
5. Inspect GitHub's requests for **all** users and teams, including read-only
   reviewers outside Mergify's `review-requested` permission scope. Apply the
   [repository's per-thread proof rule](contributing-bot-reviews.md).
   Outstanding requests, changes requested or unresolved threads hold the PR.
6. As `rmems`, verify that the pinned publisher linked the completed evidence
   for this repository, PR, head and current base. Apply `mergify-ready`,
   then request `@mergifyio queue`. Requeue requires the same qualification.

Before a review rerun, new review request or base change, have the trusted
publisher revoke qualification, dequeue and remove the label. Do
the same immediately after a push, reopened finding or external change.
Requalify before issuing another request. Never carry the status to another
PR or a queue-generated commit. If review changes can race the merge without
a reliable signal or prior invalidation, keep the queue on hold.

## CodeFactor

Verify analysis on `main` and PRs in the CodeFactor dashboard, including
security, complexity and duplication checks. The badge shows the grade.
Build outputs under `target/` are already ignored. Keep tracked sources and
test fixtures in scope. Record any future named exclusion and its reason.
