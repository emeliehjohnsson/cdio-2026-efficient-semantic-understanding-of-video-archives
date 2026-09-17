# Contributing

This project runs on Scrum. See [SCRUM.md](SCRUM.md) for the full setup (roles, sprint calendar, board structure). This file covers rules for working in it.

## Working the board

- Move your own issues across the board (`workflow::to-do → doing → review → done`) as you work on them. The board should reflect reality.
- Only pull items from `workflow::ready-for-sprint` into a sprint during Sprint Planning. If it's not ready we need to refine it first (clear description, acceptance criteria, estimate).
- Got a new idea? Open an issue and label it `workflow::proposed`. We'll refine it during backlog refinement. 

## Branches and merge requests

- Branch per issue, named `<issue-number>-short-description` (e.g. `12-add-video-loader`).
- Open a merge request early (draft is fine) and link it to its issue with `Closes #12` in the description. When merged it will auto-closes the issue and updates the board.
- At least one other team member reviews before merging to main (part of the [Definition of Done](https://gitlab.liu.se/linlu706/cdio-2026-efficient-semantic-understanding-of-video-archives/-/work_items/1)).

## Issues

- Write backlog items as user stories: *"As a `<role>`, I need `<goal>`, so that `<reason>`."*
- Include acceptance criteria and a weight estimate (Fibonacci-ish: 1, 2, 3, 5, 8, 13) before moving to `workflow::ready-for-sprint`.
- Use `priority::now` / `priority::soon` / `priority::later` for rough priority. 
- Log progress, decisions, and blockers as comments on the issue as you go. This becomes the documentation trail and can be used in the final report.

## Communication

- A few short check-ins a week (async, via comments or chat) rather than a formal daily stand-up.
- Sprint Review and Retrospective happen at the end of each sprint. See [SCRUM.md](SCRUM.md) for what each covers.

## Project roles

Roles have been appointed to each member to make sure everyone has a field where they have extra responsibility within. The roles are the following:

- Jonathan - Rapportansvarig
- Malin - Mjukvaruansvarig
- Alice - Mjukvaruansvarig
- Linus - Git-ansvarig
- Emelie - Scrummaster
