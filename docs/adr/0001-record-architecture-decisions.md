# ADR 0001: Record architecture decisions

- **Status:** Accepted
- **Date:** 2026-08-22
- **Phase:** 1

## Context

ARGUS is simultaneously a product and an experiment, and it will be read by
people who were not present when it was built -- interviewers, and me in three
months. Most of the decisions that matter here are not visible in the code:
why hybrid retrieval fuses with RRF rather than a weighted sum, why the agent
loop was hand-rolled before being ported to LangGraph, why the evaluation judge
is a different model than the one under test.

Code shows *what*. It does not show what was rejected, or why.

There is a second reason specific to this project. The research half must be
reproducible. A result is only reproducible if the configuration that produced
it, and the reasoning behind that configuration, are both recoverable.

## Decision

Every significant decision gets a short ADR in `docs/adr/`, numbered
sequentially, using Michael Nygard's format: Context, Decision, Consequences.

"Significant" means the decision was not obvious, had a real alternative, and
would be expensive to reverse. Choosing a variable name is not significant.
Choosing MySQL over Postgres is. Choosing to build a loop by hand before adopting
a framework is.

ADRs are immutable once accepted. A decision that is later reversed gets a new
ADR that supersedes the old one; the original stays in place so the history of
reasoning survives. An ADR that is quietly edited to match what the code ended up
doing is worse than no ADR, because it looks like foresight.

Each ADR records the phase it was written in, so the reasoning can be read
against what existed at the time.

## Consequences

**Good.** Design reasoning survives context loss -- including a fresh Claude
session, which is a real operational concern on a twelve-phase build. The ADR
index becomes the thing to hand an interviewer who asks "walk me through your
decisions". Revisiting a settled question is cheap, because the alternatives that
were already considered are written down.

**Bad.** ADRs cost time to write, and they go stale if the code drifts and nobody
supersedes them. There is a standing risk of writing ADRs that read as marketing
rather than analysis -- an ADR with no honest "Bad" section is a red flag, not a
good decision.

**Neutral.** The format is deliberately short. An ADR that runs past a page is
usually two decisions.
