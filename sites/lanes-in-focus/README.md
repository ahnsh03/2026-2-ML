# Lanes in Focus

This directory on `main` preserves the English draft. To edit either draft, open the [draft branch editing guide](https://github.com/ahnsh03/2026-2-ML/blob/lanes-in-focus-draft/sites/README.md). The new main project page is [CURVE](../curve/README.md).

[Public project page](https://lanes-in-focus-inha.minicargo4.chatgpt.site)

The static site in `dist/` includes the English project report, interactive lane-mask comparisons, frozen evaluation evidence and the captioned simulator demo. It needs no build step.

From this directory, run `python3 -m http.server 8000 --directory dist` and open http://localhost:8000. The research evidence is pinned to repository commit `f1741e66`.

A later visibility-aware review study is documented separately in the [follow-up brief](../../docs/baselines/visibility_policy_20261130/PROJECT_PAGE_BRIEF.md). It did not replace the deployed policy or establish physical visibility truth. The existing site and its pinned r3 evidence are retained; the follow-up was not published to the hosting service in this task.
