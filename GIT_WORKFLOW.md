# Git workflow

This document describes how Git is used in this project, from selecting a sprint issue to merging its completed work into `main`.

For the Scrum process and board setup, see [SCRUM.md](SCRUM.md). For the requirements for issues, branches, and merge requests, see [CONTRIBUTING.md](CONTRIBUTING.md).

## At a glance

| Stage | What happens | Board state |
| --- | --- | --- |
| Start | Create an issue branch and a linked draft merge request. | `workflow::to-do` → `workflow::doing` |
| Build | Make small, meaningful commits and keep the issue/MR updated. | `workflow::doing` |
| Review | Update from `main`, test, and request review. | `workflow::doing` → `workflow::review` |
| Finish | Approve and squash-merge the MR through GitLab. | `workflow::review` → `workflow::done` |

---

## 1. Start work

Before starting, confirm that the issue was refined before Sprint Planning. A sprint issue must be a user story, include acceptance criteria and a weight estimate, and have reached `workflow::ready-for-sprint` before it is added to the sprint.

For a `workflow::to-do` issue:

1. Create a branch named `<issue-number>-short-description`.

   For example, issue `#123` for converting JPEG files to PNG files could use `123-jpg-to-png`:

   ```sh
   git switch -c 123-jpg-to-png
   ```

2. Push the branch.

   ```sh
   git push -u origin 123-jpg-to-png
   ```

3. Open gitlab and look under merge requests. Push **create merge request** targeting `main` immediately. Include `Closes #123` in its description.

4. Move the issue from `workflow::to-do` to `workflow::doing` on the GitLab issue board.

> `Closes #123` links the MR to the issue, but GitLab closes the issue only when the MR is merged into `main`.

Note that #123 should be changed to the actual issue number.

Opening the MR early gives everyone visibility into ongoing work and creates one shared place for discussion.

## 2. Build the change

Keep commits small and meaningful. Messages can be brief, but must describe the change. For example:

```sh
git add filename.fileending
git commit -m "add JPG-to-PNG conversion"
git push
```

A commit can include more than one related file:

```sh
git add file1.fileending1 file2.fileending2
```

Push commits regularly: the branch history and draft MR then provide the normal progress trail. Add an issue or MR comment only when context is needed that the code and commit history do not show, such as a decision, blocker, or external link.

## 3. Request review

When the work is complete and tested on the issue branch, prepare it for review:

- Ensure the implementation meets the issue's acceptance criteria.
- Add appropriate comments or documentation for structs, classes, and functions. At a minimum, function documentation should explain inputs and outputs.
- Update the branch with the current `main` branch and resolve any conflicts.

  ```sh
  git switch 123-jpg-to-png
  git fetch origin
  git merge origin/main
  ```

- Test the code again with the updated branch.
- Mark the draft MR as ready for review.
- Move the issue to `workflow::review`.

> Do not merge the issue branch into `main` locally. The approved merge request is the only route into `main`.

## 4. Merge and finish

An issue can move to done after at least one other team member has reviewed and approved the merge request. If review finds problems, move the issue back to `workflow::doing`, address the feedback, and request review again.

When the MR is approved and its checks pass, merge it in GitLab with **Squash commits** enabled. Currently gitlab merges are required to have squash commits enabled. Squashing turns the issue branch's commits into one meaningful commit on `main`.

After the MR is merged:

1. GitLab automatically closes the linked issue because the MR description contains `Closes #<issue>`.
2. Confirm that the issue is in `workflow::done`.
3. Delete the source branch if it is no longer needed.



