# How to Contribute

We'd love to accept your patches and contributions to this project.

## Before you begin

### Sign our Contributor License Agreement

Contributions to this project must be accompanied by a
[Contributor License Agreement](https://cla.developers.google.com/about) (CLA).
You (or your employer) retain the copyright to your contribution; this simply
gives us permission to use and redistribute your contributions as part of the
project.

If you or your current employer have already signed the Google CLA (even if it
was for a different project), you probably don't need to do anything else.

If you have not yet signed the Google CLA, please visit
<https://cla.developers.google.com/> to submit it.

### Review our community guidelines

This project follows
[Google's Open Source Community Guidelines](https://opensource.google/conduct/).

## Contribution process

1. Fork the repository and create a branch from `main`.
2. Make your changes, keeping `#![forbid(unsafe_code)]` intact.
3. Run tests (`pytest`), formatting (`cargo fmt --check`) and lints
   (`cargo clippy --all-targets -- -D warnings`) before opening a
   pull request.
4. Open a pull request against `main`. All submissions, including submissions by
   project members, require review.
