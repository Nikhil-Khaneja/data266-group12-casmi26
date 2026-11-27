# Team management: open items (taken over from PM, 2026-11-26)

## Who manages what (decided by Nikhil, 2026-11-26)
| Level | Owner | Scope |
|---|---|---|
| Group | **Senior Manager** | Shibin, Saket, Manjot; TEAM_PLAN, CHARTER, RULES_CHECK approvals for the team; timeline; this repo and its PRs; daily submission-slot count |
| Personal | **PM** | Nikhil's private repo and Track 1 (NK-xx) with Dev, QA and GPU_DEV; hands finished Track 1 pieces to the Manager for the `nikhil` branch |

The copies of the team docs in this repo are the source of truth. PM's plan is `docs/TEAM_PLAN.md`; this file tracks what is still open at group level.

## Decisions waiting for Nikhil (TEAM_PLAN section 9)
| # | Decision | Recommendation |
|---|---|---|
| 1 | Confirm track owners (Shibin 2, Manjot 3, Saket 4) | Confirm as proposed; each matches the member's proposal focus |
| 2 | Who submits: PM only (charter rule 3), or each member from their own account | Members submit their own models from their own account (the course asks for it; Kaggle 3.5a allows it), only after a log row and Nikhil's OK in the submission issue |
| 3 | Does the 0.199 gate (charter rule 13) apply to members' first models? | No for each member's first model of each architecture (course requirement); yes for everything after |
| 4 | Approve a PubChem subset for class 2 coverage | Decide after the COCONUT gains are measured |

## Team actions
| Item | Owner | Due |
|---|---|---|
| Add collaborators to this repo: Shibin, Saket, Manjot (Settings > Collaborators, role Write) | Nikhil | now |
| Put each member's GitHub login into `.github/CODEOWNERS` | Manager | after invites are accepted |
| Share the private Kaggle datasets `casmi26-external-pool` (and wheels if needed) with each member's Kaggle account | Nikhil | 11-29 |
| Identify the unlogged 0.137 submission of 2026-11-26 05:03 UTC (ref 58927680); owner adds a log row (likely Manjot, MK-00) | Manjot | 11-29 |
| Submit NK-05 | Nikhil | next free slot |
| Name the owner for the experiment log and report coordination | Nikhil | 11-29 |
| Confirm the course cutoff date | Nikhil | 11-29 |
| Each member: track confirmed, README filled, data + split + pool working, first Val A number logged | each member | Sun 11-29 |
| First submission per member | each member | Wed 12-02 |
| **Entry and team-merger deadline** | all | 12-07 23:59 UTC |

## Repo settings to check
- Branch protection on `main` (require a PR and 1 review, block force-push). GitHub only enforces this on private repos with a paid plan (Pro or Team). On the free plan the rule in `CONTRIBUTING.md` is by agreement.
- Default branch: `main`. Member branches: `nikhil`, `shibin`, `saket`, `manjot`.
