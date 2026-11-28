# ADR-NNN: <Short Title>

- **Status**: Proposed | Accepted | Superseded by ADR-XXX | Deprecated
- **Date**: YYYY-MM-DD
- **Owner**: <Name>
- **Related**: Architecture Charter / Phase Checklist / Issue

## Context

What technical, hardware, or operational problem are we solving? Include concrete constraints (e.g., M1 Mac mini 16GB RAM, `<= 6 GiB` inference budget, disk limits, licensing constraints).

## Decision

State the chosen architecture or design decision clearly and concisely.

## Alternatives Considered

1. **Option A**: Pros / Cons / Why rejected or deferred.
2. **Option B**: Pros / Cons / Why rejected or deferred.

## Consequences & Risk Guardrails

- **Positive**: Expected improvements (e.g., successful tasks/hour, TTFT, KV cache reuse, J/successful task).
- **Trade-offs / Risks**: Complexity, maintenance burden, licensing or compatibility caveats.
- **Memory & Swap Impact**: Expected RSS footprint and swap delta behavior on M1 16GB.
- **Rollback / Exit Criteria**: Measurable condition under which this decision will be reverted or replaced.

## Verification Evidence

- Benchmark run ID / JSONL path / test output confirming the decision.
