# Data Pipeline Certification Requirements

**Owner:** Platform Engineering
**Audience:** Data engineers seeking certification for production pipelines

## Purpose

Certification is the control that lets an analytics result be quoted on an
executive dashboard. It is not a code review and it is not a security audit; it
is a check that a pipeline's output can be traced, reproduced and explained.

## Prerequisites

All four must be satisfied before a certification review is scheduled:

1. **Lineage declared.** Every output column has a declared upstream source, in
   the lineage manifest, checked into version control. A column whose origin
   cannot be named is not certifiable, regardless of how it was built.
2. **Deterministic replay.** The pipeline can be re-run against a pinned input
   snapshot and produces byte-identical output. Non-deterministic transforms
   (unseeded sampling, `now()` captured mid-run, unordered iteration) disqualify
   the pipeline.
3. **Idempotent writes.** Re-running against the same input does not duplicate
   rows. Upserts must be keyed on a business key, not a surrogate id.
4. **Owned and staffed.** A named team owns the pipeline and has a documented
   on-call rotation. An unowned pipeline is a production incident waiting to
   happen, regardless of quality.

## Required controls

- Schema contract enforced in CI. A breaking change fails the build.
- Freshness SLO published and monitored, with an alert at twice the SLO.
- Backfill procedure documented and rehearsed at least once per year.
- Personally identifiable information classified and, where present, masked at
  rest.

## Review process

1. Engineer submits the lineage manifest and the replay evidence.
2. Platform Engineering verifies determinism by executing the replay themselves.
   Engineer-supplied evidence is not sufficient.
3. Security reviews PII classification.
4. Certification is granted for a specific pipeline version. Material changes
   invalidate it and require re-certification.

## Expiry

Certification lapses after 12 months, or immediately on a change to the upstream
source schema. Lapsed pipelines are blocked from feeding executive dashboards.
