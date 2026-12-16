---
title: Deploying to production
department: engineering
---
# Deploying to production

## Release windows

Production deploys are allowed Monday to Thursday between 09:00 and 17:00 local time,
and on Friday until 12:00. Deploys outside these windows need approval from the on-call
engineering manager. During the December freeze only security fixes are deployed.

## Requirements

Every change needs a green CI run and one approving review. Database migrations must be
backwards compatible with the previous release, so that a rollback never needs a migration.

## Rollouts

Services roll out with canary releases: 5% of traffic for 15 minutes, then 50%, then 100%.
The rollout stops automatically if the error rate rises above 1% or p95 latency doubles.

## Rollback

Roll back first and investigate later. Any engineer can run a rollback without approval.
Write a short summary in the #deploys channel when you do.
