# CDIO 2026 - Efficient Semantic Understanding of Video Archives

## Video processing batches

Set `video_frame_ram_gb` in `src/config.py` to choose the raw RGB image budget
per processing batch (decimal GB). The frame count is calculated once per video
using the dimensions after resizing:
`floor(GB * 1_000_000_000 / (processed_width * processed_height * 3))`.
For example, 1 GB holds 5,086 RGB frames at 256×256 pixels. A budget smaller than
one processed frame is rejected. Allow extra RAM for decoding one original frame,
Pillow storage, Python objects, FFmpeg and processing modules; this setting is not
a cap on total process memory.

Both mains use `src/Utils/read_video_frames.py`. Frames are decoded sequentially
with no sampling or FPS conversion. If either dimension exceeds 256 pixels, each
frame is resized to exactly 256×256 with OpenCV's bilinear `INTER_LINEAR`
interpolation; this changes the aspect ratio for nonsquare images. Frames already
within 256×256 keep their original dimensions. Batches contain
a fixed number of frames per video, except for the shorter final batch. Processing
does not write extracted images or split video files to disk. The database stores
inclusive frame indexes relative to the original video and one embedding per
detected scene. Each batch is segmented independently, so a batch edge also splits
any shot/scene crossing it. Rebuild the database to apply a different batch budget.

FPS comes from the first video stream's metadata. If unavailable, it is estimated
by counting frames decoded from the first second in a separate decoder pass.
This is an estimate for variable-rate or subsecond clips and does not affect which
frames are processed. Query fine search handles scenes crossing batch boundaries
and streams matches into the debug MP4, using the first matching video's FPS and
resolution for the combined output.

Install the Python dependencies, including OpenCV, in your environment with
`python3 -m pip install -r requirements.txt`. FFmpeg and ffprobe must be on `PATH`,
as before. Run the existing regression checks with:

```sh
python3 -m unittest discover -s tests -v
```

## Database building

After setting up the config properly with correct paths, run database_main.py.
Note that for a long dataset this can take some time (MSRVTT ~ 3 hours), after this
is done run from Utils database_utils.py, this will reformat the .json database file
into a separete .npy and .index.json. .npy stores all the embeddings stacked and
.index.json is used to index video file names to the correct rows in the .npy file.

After a database is built query_main.py can be ran, if everything went right in the 
database building this should work without any issues, make sure to configure 
max_num_candidates_coarse_search to match the max number of videos that should
be output.

## SBD dataset evaluation

Run `python3 src/Database/SBD/SBD_test.py` after installing the requirements.
No CLI options are needed. Edit `DATASET_PATH`, `SBD_METHOD` and `RAM_GB` at the
top of that file. Paths are relative to the project root unless absolute. By
default, the evaluator uses `dataset/BBC` and the SBD method and RAM budget from
`config.py`. The detector uses its configured settings without a threshold sweep.

The dataset must contain `Videos/` and `SBDLabels/`. Label files contain BBC-style
zero-based inclusive `start end` frame pairs, one shot per line. Videos match labels
by filename stem, or by BBC numeric ID (`bbc_01.mp4` matches
`01_From_Pole_to_Pole.txt`). The first shot is excluded; each later shot's start is
a reference boundary, including starts following gaps in the labels.

Evaluation imports the existing SBD module and uses the same shared decoder,
resizing and RAM-sized batches as database processing. Forced batch starts are
excluded from detected cuts. Since SBD restarts per batch, true cuts exactly at
batch edges can be missed. Predictions and references are matched one-to-one
within ±1 frame. Counts are summed across videos before calculating
precision, recall and `F1 = 2 * P * R / (P + R)`; zero denominators yield zero.

The script prints precision, recall and F1 at a fixed ±1-frame matching tolerance.
Each video is decoded once and the existing SBD function runs once per batch.

## Getting started

To make it easy for you to get started with GitLab, here's a list of recommended next steps.

Already a pro? Just edit this README.md and make it your own. Want to make it easy? [Use the template at the bottom](#editing-this-readme)!

## Add your files

* [Create](https://docs.gitlab.com/user/project/repository/web_editor/#create-a-file) or [upload](https://docs.gitlab.com/user/project/repository/web_editor/#upload-a-file) files
* [Add files using the command line](https://docs.gitlab.com/topics/git/add_files/#add-files-to-a-git-repository) or push an existing Git repository with the following command:

```
cd existing_repo
git remote add origin https://gitlab.liu.se/linlu706/cdio-2026-efficient-semantic-understanding-of-video-archives.git
git branch -M main
git push -uf origin main
```

## Integrate with your tools

* [Set up project integrations](https://gitlab.liu.se/linlu706/cdio-2026-efficient-semantic-understanding-of-video-archives/-/settings/integrations)

## Collaborate with your team

* [Invite team members and collaborators](https://docs.gitlab.com/user/project/members/)
* [Create a new merge request](https://docs.gitlab.com/user/project/merge_requests/creating_merge_requests/)
* [Automatically close issues from merge requests](https://docs.gitlab.com/user/project/issues/managing_issues/#closing-issues-automatically)
* [Enable merge request approvals](https://docs.gitlab.com/user/project/merge_requests/approvals/)
* [Set auto-merge](https://docs.gitlab.com/user/project/merge_requests/auto_merge/)

## Test and Deploy

Use the built-in continuous integration in GitLab.

* [Get started with GitLab CI/CD](https://docs.gitlab.com/ci/quick_start/)
* [Analyze your code for known vulnerabilities with Static Application Security Testing (SAST)](https://docs.gitlab.com/user/application_security/sast/)
* [Deploy to Kubernetes, Amazon EC2, or Amazon ECS using Auto Deploy](https://docs.gitlab.com/topics/autodevops/requirements/)
* [Use pull-based deployments for improved Kubernetes management](https://docs.gitlab.com/user/clusters/agent/)
* [Set up protected environments](https://docs.gitlab.com/ci/environments/protected_environments/)

***

# Editing this README

When you're ready to make this README your own, just edit this file and use the handy template below (or feel free to structure it however you want - this is just a starting point!). Thanks to [makeareadme.com](https://www.makeareadme.com/) for this template.

## Suggestions for a good README

Every project is different, so consider which of these sections apply to yours. The sections used in the template are suggestions for most open source projects. Also keep in mind that while a README can be too long and detailed, too long is better than too short. If you think your README is too long, consider utilizing another form of documentation rather than cutting out information.

## Name
Choose a self-explaining name for your project.

## Description
Let people know what your project can do specifically. Provide context and add a link to any reference visitors might be unfamiliar with. A list of Features or a Background subsection can also be added here. If there are alternatives to your project, this is a good place to list differentiating factors.

## Badges
On some READMEs, you may see small images that convey metadata, such as whether or not all the tests are passing for the project. You can use Shields to add some to your README. Many services also have instructions for adding a badge.

## Visuals
Depending on what you are making, it can be a good idea to include screenshots or even a video (you'll frequently see GIFs rather than actual videos). Tools like ttygif can help, but check out Asciinema for a more sophisticated method.

## Installation
Within a particular ecosystem, there may be a common way of installing things, such as using Yarn, NuGet, or Homebrew. However, consider the possibility that whoever is reading your README is a novice and would like more guidance. Listing specific steps helps remove ambiguity and gets people to using your project as quickly as possible. If it only runs in a specific context like a particular programming language version or operating system or has dependencies that have to be installed manually, also add a Requirements subsection.

## Usage
Use examples liberally, and show the expected output if you can. It's helpful to have inline the smallest example of usage that you can demonstrate, while providing links to more sophisticated examples if they are too long to reasonably include in the README.

## Support
Tell people where they can go to for help. It can be any combination of an issue tracker, a chat room, an email address, etc.

## Roadmap
If you have ideas for releases in the future, it is a good idea to list them in the README.

## Contributing
State if you are open to contributions and what your requirements are for accepting them.

For people who want to make changes to your project, it's helpful to have some documentation on how to get started. Perhaps there is a script that they should run or some environment variables that they need to set. Make these steps explicit. These instructions could also be useful to your future self.

You can also document commands to lint the code or run tests. These steps help to ensure high code quality and reduce the likelihood that the changes inadvertently break something. Having instructions for running tests is especially helpful if it requires external setup, such as starting a Selenium server for testing in a browser.

## Authors and acknowledgment
Show your appreciation to those who have contributed to the project.

## License
For open source projects, say how it is licensed.

## Project status
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.
