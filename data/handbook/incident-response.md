---
title: Incident response
department: engineering
---
# Incident response

## Severity levels

Severity 1 means customers cannot book or track shipments. Severity 2 means a major feature is
degraded for many customers. Severity 3 is a minor bug or a problem affecting a single customer.

## Roles

Every severity 1 or 2 incident has an incident commander who coordinates, and a communications
lead who updates the status page. The commander should not be the person debugging.

## Communication

For severity 1, post the first status page update within 20 minutes and then at least every
30 minutes until the incident is resolved. Customer success is told directly for any incident
affecting enterprise customers.

## Postmortems

Write a blameless postmortem for every severity 1 and 2 incident within 5 working days.
Action items get an owner and a due date and are reviewed in the weekly operations meeting.
