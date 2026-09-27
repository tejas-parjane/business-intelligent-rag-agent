# Enterprise Customer Onboarding Runbook

**Owner:** Customer Success
**Audience:** Onboarding engineers, account managers

## Prerequisites

Before an enterprise account can be onboarded, all of the following must be
complete:

- Executed order form attached to the account record.
- Billing contact and a purchase-order number recorded.
- Data processing agreement countersigned by the customer's legal team.
- Security questionnaire returned (SOC 2 report shared; penetration-test summary
  shared under NDA).
- Named technical sponsor identified on the customer side.

Onboarding does not start until the data processing agreement is countersigned.
Delays in the DPA account for most of the onboarding slippage reported in 2025.

## Phase 1: provisioning (week 0-1)

Provision the tenant in the customer's requested region. Confirm the region
matches the billing region; a mismatch causes cross-region data transfer, which
requires a separate approval and has repeatedly delayed go-live.

Grant roles: one Billing Admin, up to five Analyst roles, and read-only access
for the executive sponsor. Do not grant Workspace Admin outside the customer's
named sponsor.

## Phase 2: data connection (week 1-3)

Connect the customer's source systems. The Analytics Platform requires a
read-only database role scoped to the reporting schema. The standard engagement
includes:

- One primary warehouse connection.
- One streaming source, if the customer has event data.
- The Custom Report Builder is configured against the primary connection only.

Validate the connection with a schema-only dry run before enabling scheduled
syncs. A failed first sync on a 2 TB warehouse is expensive in both time and
customer trust.

## Phase 3: enablement (week 3-5)

Deliver the Training Workshop to up to eight participants. Record attendance,
because workshop attendance is the strongest predictor of month-three active
usage. Customers who skip the workshop show a 40% lower active-user rate at
month three.

## Phase 4: hypercare (week 5-8)

Weekly office hours for the first month, then fortnightly. Escalate to the
account manager if the customer has not created a scheduled report by day 45;
this is the standard early-warning signal for churn in the first 90 days.

## Common failure modes

- DPA not countersigned: onboarding started early, then paused. Avoid.
- Region mismatch: adds two to three weeks. Verify before provisioning.
- No technical sponsor: escalation path collapses after hypercare. Escalate
  during phase 1.
- Workshop skipped: month-three active usage drops sharply. Reschedule rather
  than skip.
