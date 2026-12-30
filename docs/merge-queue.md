# Merge queue

Keep queue requests on hold until the [configuration](../.mergify.yml) is
on `main` and its hold behavior has been verified. Before activation, verify
branch protections, the `mergify-ready` label, and collection-only Test
Engine settings with retries and quarantine off. Repository settings changes
require separate owner authorization.

The `ai-dissect/reviewed-head` commit status records the owner's review.
Inventory every account, app and workflow with permission to publish that
status. A bare status name cannot authenticate its author. Qlty has published
[commit statuses on #91](https://api.github.com/repos/rmems/ai-dissect/commits/40ae638e52a12af029b78b974b2cc8931cfce9d5/statuses).
Keep this draft out of the queue and keep the opt-in label unprovisioned
until an owner-controlled publisher is verified and pinned in both stages.

## Qualify a pull request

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
6. As `rmems`, publish a successful `ai-dissect/reviewed-head` status on the
   reviewed SHA linking the evidence for this PR and base. Recheck the
   publisher, PR, head and base. Apply `mergify-ready`, then explicitly
   request `@mergifyio queue`. Requeue requires the same qualification.

Before a review rerun, new review request or base change, mark the status
pending on the previously qualified SHA, dequeue and remove the label. Do
the same immediately after a push, reopened finding or external change.
Requalify before issuing another request. Never carry the status to another
PR or a queue-generated commit. If review changes can race the merge without
a reliable signal or prior invalidation, keep the queue on hold.

## CodeFactor

Verify analysis on `main` and PRs in the CodeFactor dashboard, including
security, complexity and duplication checks. The badge shows the grade.
Build outputs under `target/` are already ignored. Keep tracked sources and
test fixtures in scope. Record any future named exclusion and its reason.
