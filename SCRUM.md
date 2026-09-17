# Scrum Setup (TSBB22)

This project uses Scrum as its process framework. This document explains what that means in practice and how it maps onto this GitLab project.

## Roles (might need refinement)

Everyone on the team writes code. These roles are about *who's responsible for what decision*, not a separate job.

- **Product Owner** - decides what work matters most and in what order. Keeps the backlog sorted by priority and decides when something is actually finished from the user's/customer's point of view.
- **Scrum Master** - makes sure the team's process actually happens: schedules and runs the planning/review/retrospective meetings (see Ceremonies below) and chases down anything blocking a teammate (such as unclear requirements) so it gets resolved instead of the person just sitting stuck. Rotates sprint-to-sprint (confirm this with the examiner).
- **Development Team** - everyone. Builds the thing, including whoever is also Product Owner or Scrum Master that sprint.

## The three core things we track

- **Product backlog** - the full list of everything that might get built, as GitLab Issues, sorted by priority (`priority::*` labels and board position - see below).
- **Sprint backlog** - the slice of the backlog the team has committed to finishing in the current two-week sprint. This is just the board (see below), filtered to the current sprint's milestone.
- **Increment** - the working software built so far, stacking up sprint after sprint. Only counts if it actually meets the team's [Definition of Done](https://gitlab.liu.se/linlu706/cdio-2026-efficient-semantic-understanding-of-video-archives/-/work_items/1). Code that's written but not reviewed/tested/merged doesn't count yet. This is what gets shown at each Sprint Review.

## How Scrum concepts map onto GitLab

| Scrum concept | GitLab feature |
|---|---|
| A task or user story on the backlog | An Issue |
| How big/hard a task is estimated to be | The Issue's weight |
| A sprint | A Milestone (has a start date and a due date) |
| The sprint backlog | The Issue Board, filtered to the current milestone |
| The board's columns | Label lists on the "Scrum Issue board", one per `workflow::*` label |
| The sprint's goal, in one sentence | Written into the Milestone's description field |
| "This can't start until that's done" | Linked issues (blocks / is blocked by) |

## Labels

**Workflow labels** - these are the board columns. Every issue has exactly one of these at a time:

`workflow::proposed` → `workflow::needs-refinement` → `workflow::ready-for-sprint` → `workflow::to-do` → `workflow::doing` → `workflow::review` → `workflow::done` (→ `workflow::cancelled`, if something is dropped)

Only issues labeled `workflow::ready-for-sprint` are allowed to be pulled into a sprint during Sprint Planning. Anything less finished than that needs to be fleshed out first (see Definition of Ready).

**Priority labels** - a rough sense of urgency, not a strict ranking:

`priority::now`, `priority::soon`, `priority::later`

Don't overthink priority. It just gives a rough idea of urgency. 

## The board

Open it under **Plan → Issue boards → "Scrum Issue board"**. It has one column (a "label list") per `workflow::*` label, in the order listed above. This is the one shared board for the whole team — everyone uses this same board, we don't split into separate ones.

## Sprint calendar

| Milestone | Start | Due | Notes |
|---|---|---|---|
| Sprint 0 – Setup & Backlog | 2026-09-14 | 2026-09-23 | Set up GitLab + write the initial backlog (this is a graded deliverable) |
| Sprint 1 | 2026-09-24 | 2026-10-04 | |
| Sprint 2 | 2026-10-05 | 2026-10-18 | |
| Sprint 3 | 2026-10-19 | 2026-11-01 | |
| Sprint 4 | 2026-11-02 | 2026-11-15 | |
| Sprint 5 | 2026-11-16 | 2026-11-29 | |
| Hardening / Report Sprint | 2026-11-29 | 2026-12-07 | Finish loose ends, polish for the 2026-12-07 presentation |
| Wrap-up | 2026-12-07 | 2026-12-13 | Fold presentation feedback into the final report |

Every sprint from Sprint 1 on is two weeks long. Each milestone's description field should have that sprint's goal in it. Write it in during that sprint's Planning meeting.

## The recurring meetings ("ceremonies")

- **Backlog refinement** - not a meeting but an ongoing habit. New ideas start as `workflow::proposed`. Whenever someone has time  discuss a proposed idea, nail down what it actually means and what "done" looks like for it, then move it to `workflow::needs-refinement` and eventually `workflow::ready-for-sprint`.
- **Sprint Planning** (start of each sprint, meeting with the whole team, ~30–60 min) - look at what's `ready-for-sprint`, decide together what fits in the next two weeks, break down anything still too big, agree on a one-sentence goal for the sprint (write it into the milestone description), and everyone picks at least one issue to own.
- **During the sprint** - move your own issues across the board yourself as you work on them (`to-do → doing → review → done`). Nobody needs to ask for permission. Leave comments on issues as you go (what you decided, what's blocking you, links to commits/MRs). This is both useful to the team and becomes material for the final report. Link merge requests to the issue they close (`Closes #12` in the MR description) so the issue closes automatically when it's merged. A couple of times a week, do a quick check-in with the team: what you did, what's next, what's blocking you.
- **Sprint Review** (end of sprint, team + supervisor) - show what's actually done, not what's half-finished. Use feedback to update the backlog.
- **Sprint Retrospective** (end of sprint, team only, ~15–30 min) - talk about what worked and what didn't, and agree on one or two concrete changes for next sprint. Turn those changes into backlog issues so they don't get forgotten.

## Definition of Ready / Definition of Done

What has to be true before an issue can enter a sprint, and what has to be true before it can be closed. See the pinned issue: [Definition of Ready / Definition of Done](https://gitlab.liu.se/linlu706/cdio-2026-efficient-semantic-understanding-of-video-archives/-/work_items/1)