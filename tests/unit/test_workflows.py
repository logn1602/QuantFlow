"""tests/unit/test_workflows.py

Checks on the GitHub Actions workflows and the Makefile's full-pipeline
target, read as text.

The workflows decide what runs in production and in CI, and nothing else
tests them: a step that is dropped or reordered still produces a green run.
These read the YAML as plain text rather than parsing it, so they need no
YAML dependency.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
DAILY_REFRESH = (WORKFLOWS / "daily_refresh.yml").read_text(encoding="utf-8")
CI = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
MAKEFILE = (ROOT / "Makefile").read_text(encoding="utf-8")


def _step_order(workflow, *runs):
    """Positions of each `run:` command in the workflow text, in order given."""
    positions = []
    for command in runs:
        index = workflow.find(command)
        assert index != -1, f"missing step: {command}"
        positions.append(index)
    return positions


def test_daily_refresh_stores_daily_bars_before_any_stage_reads_prices():
    positions = _step_order(
        DAILY_REFRESH,
        "quantflow.ingestion.yfinance_fetcher --intraday",
        "quantflow.ingestion.yfinance_fetcher --daily",
        "python -m quantflow.features.indicators",
        "python -m quantflow.pipelines.run_models",
    )
    assert positions == sorted(positions)


def _pytest_markers(workflow):
    match = re.search(r'pytest[^\n]*?-m "([^"]+)"', workflow)
    return match.group(1) if match else None


def test_the_daily_refresh_runs_cis_test_selection_less_the_trending_tests():
    """A bare `pytest -q` also ran the eval suite, which CI deliberately
    excludes, so the two disagreed about what a passing run means. The one
    difference now: the trending tier's tests, which CI and trending.yml run,
    are left out, so one can never stop the core's data steps on a
    forward-test day (docs/trending.md, section 12)."""
    assert _pytest_markers(CI) == "not eval and not integration"
    assert _pytest_markers(DAILY_REFRESH) == f"{_pytest_markers(CI)} and not trending"


LOCKED_INSTALL = "uv sync --locked --extra dev"


def test_the_daily_refresh_installs_the_versions_in_uv_lock_as_ci_does():
    """The evaluation ran on uv.lock's versions. requirements.txt set floors
    then, so pip installed whatever was newest on the runner, and a different
    library version can give a different forecast from the same data.
    --locked fails the install, in CI first, if uv.lock no longer matches
    pyproject.toml."""
    assert "pip install -r" not in DAILY_REFRESH
    assert LOCKED_INSTALL in DAILY_REFRESH
    assert CI.count("uv sync") == CI.count(LOCKED_INSTALL) > 0
    # Each command runs in the locked environment, not the runner's Python.
    commands = re.findall(r"(\S+ \S+ )?(python -m \S+|pytest -m)", DAILY_REFRESH)
    assert commands, "no python or pytest commands found"
    for prefix, command in commands:
        assert prefix == "uv run ", command


def test_ci_runs_on_pushes_to_every_phase_branch_prefix():
    match = re.search(r"push:\s*\n\s*branches:\s*\[([^\]]*)\]", CI)
    assert match, "no push branches list in ci.yml"
    branches = {b.strip().strip("'\"") for b in match.group(1).split(",")}
    assert {"main", "fix/**", "feat/**", "docs/**", "chore/**"} <= branches


def test_the_workflow_tracks_the_same_tickers_as_env_example():
    workflow = re.search(r"^\s*TICKERS:\s*(\S+)", DAILY_REFRESH, re.MULTILINE)
    example = re.search(
        r"^TICKERS=(\S+)",
        (ROOT / ".env.example").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert workflow and example
    assert workflow.group(1) == example.group(1)


PRICE_READING_STAGES = (
    "python -m quantflow.features.indicators",
    "python -m quantflow.features.anomalies",
    "python -m quantflow.pipelines.run_models",
    "python -m quantflow.pipelines.backtest",
)


def test_the_split_guard_runs_after_the_fetch_and_before_any_stage_reads_prices():
    guard = "python -m quantflow.ingestion.split_guard"
    fetch, guard_at = _step_order(
        DAILY_REFRESH, "quantflow.ingestion.yfinance_fetcher --daily", guard
    )
    assert fetch < guard_at
    for stage, at in zip(
        PRICE_READING_STAGES,
        _step_order(DAILY_REFRESH, *PRICE_READING_STAGES),
        strict=True,
    ):
        assert guard_at < at, f"{stage} runs before the split guard"


def test_make_all_runs_the_split_guard_before_any_stage_reads_prices():
    """make all is the README's re-runnable full pipeline, run against the
    same database as the workflow, so it needs the same guard."""
    target = re.search(r"^all:\n((?:\t.*\n)+)", MAKEFILE, re.MULTILINE)
    assert target, "no all: target in the Makefile"
    seed, guard_at = _step_order(
        target.group(1),
        "python -m quantflow.pipelines.seed",
        "python -m quantflow.ingestion.split_guard",
    )
    assert seed < guard_at
    for stage, at in zip(
        PRICE_READING_STAGES,
        _step_order(target.group(1), *PRICE_READING_STAGES),
        strict=True,
    ):
        assert guard_at < at, f"{stage} runs before the split guard"


def _steps(workflow):
    """Each step's text keyed by its name, in workflow order."""
    parts = re.split(r"^      - name: (.+)$", workflow, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


STEPS = _steps(DAILY_REFRESH)
SENTIMENT = "Analyze news sentiment"


def _condition(step):
    match = re.search(r"^\s+if: (.+)$", STEPS[step], re.MULTILINE)
    return match.group(1) if match else None


def test_daily_refresh_runs_one_at_a_time_without_cancelling():
    """A manual run started during the scheduled one interleaved its writes
    with it. A running refresh is never cancelled; the newer one waits."""
    assert re.search(
        r"^concurrency:\n  group: daily-refresh\n  cancel-in-progress: false$",
        DAILY_REFRESH,
        re.MULTILINE,
    )


# The data steps, by id, in order: each runs only if every step before it
# succeeded (no condition of its own), and the models need all of them.
DATA_STEPS = {
    "fetch_intraday": "Fetch latest 15-min bars",
    "fetch_daily": "Fetch daily bars",
    "split_guard": "Check stored prices against Yahoo (split guard)",
    "indicators": "Compute technical indicators",
    "anomalies": "Detect anomalies",
}
AFTER_THE_TESTS = "${{ !cancelled() && steps.tests.outcome == 'success' }}"


def test_a_failed_sentiment_step_fails_the_run_but_the_models_still_run():
    """FinBERT not loading, or every feed failing, fails the sentiment step,
    and so the run, but the models still train, on the sentiment already
    stored: their condition names every data step and not the news."""
    assert re.search(r"^\s+id: sentiment$", STEPS[SENTIMENT], re.MULTILINE)
    assert "continue-on-error" not in STEPS[SENTIMENT]
    needed = " && ".join(f"steps.{i}.outcome == 'success'" for i in DATA_STEPS)
    assert _condition("Run all 5 forecasting models") == (
        f"${{{{ !cancelled() && {needed} }}}}"
    )
    assert _condition("Run strategy backtest") == (
        "${{ !cancelled() && steps.models.outcome == 'success' }}"
    )


def test_a_failed_split_guard_still_stops_every_stage_after_it():
    """The data steps chain: each runs only if every step before it
    succeeded, so a failed guard stops the indicators and the anomalies, and
    the models wait for all five. A plain !cancelled() on any of them would
    run it after a failed guard."""
    names = list(STEPS)
    for step_id, name in DATA_STEPS.items():
        assert re.search(rf"^\s+id: {step_id}$", STEPS[name], re.MULTILINE), name
        assert _condition(name) is None, name
        assert "continue-on-error" not in STEPS[name], name
    order = [names.index(name) for name in DATA_STEPS.values()]
    assert order == sorted(order)
    assert order[-1] < names.index("Run all 5 forecasting models")


def test_the_news_still_runs_after_a_failed_data_step():
    """Yahoo's RSS feeds show only current headlines, so a day not fetched is
    lost for good, and the forward test needs a fetch every trading day. The
    news ran only when every step before it had succeeded: a throttled split
    guard or a failed fetch cost the day's news (full-diff review,
    2026-11-12). It now needs only the tests, as does the model it loads."""
    assert re.search(r"^\s+id: tests$", STEPS["Run tests"], re.MULTILINE)
    assert _condition(SENTIMENT) == AFTER_THE_TESTS
    assert _condition("Cache the FinBERT model") == AFTER_THE_TESTS
    names = list(STEPS)
    assert names.index("Detect anomalies") < names.index(SENTIMENT)


DB_SECRETS = ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")


def test_the_refresh_gives_the_database_secrets_to_the_steps_that_connect_alone():
    """The login is postgres, which owns every table and which row-level
    security does not apply to. In the job's env every step held it:
    setup-uv, the caches, the install that builds ta from its source, and
    the test suite (full-diff review, 2026-11-12). Each step that connects
    now names all five itself, and no other step has any; the tests get
    CI's dummy password."""
    assert "secrets." not in _job_header(DAILY_REFRESH, "refresh-data")
    connecting = [
        name for name, step in STEPS.items() if "python -m quantflow." in step
    ]
    assert connecting == [*DATA_STEPS.values(), SENTIMENT,
                          "Run all 5 forecasting models", "Run strategy backtest"]  # fmt: skip
    for name, step in STEPS.items():
        for secret in DB_SECRETS:
            given = f"{secret}: ${{{{ secrets.{secret} }}}}" in step
            assert given == (name in connecting), (name, secret)
    assert "DB_PASSWORD: ci-not-a-real-password" in STEPS["Run tests"]


def test_the_refresh_has_a_backup_schedule_that_starts_before_the_news_cutoff():
    """GitHub says a scheduled run can be dropped when it is busy, and the
    forward test of the news needs a fetch every trading day. The backup runs
    Tuesday to Saturday, for the session of the night before, early enough
    that one started as late as GitHub has started the 22:30 run (8 hours,
    docs/evaluation.md, D7) still begins before the news cutoff, 12:00 UTC
    the next day."""
    from quantflow.utils.trading_calendar import NEWS_CUTOFF_AFTER_DATE

    crons = re.findall(r"^    - cron: '([^']+)'", DAILY_REFRESH, re.MULTILINE)
    assert crons == ["30 22 * * 1-5", "17 3 * * 2-6"]
    minute, hour = (int(field) for field in crons[1].split()[:2])
    cutoff_hour = NEWS_CUTOFF_AFTER_DATE.total_seconds() / 3600 - 24
    assert hour + minute / 60 + 8 < cutoff_hour


def test_the_refresh_runs_only_when_its_gate_finds_work_or_cannot_tell():
    """Whichever run of a session comes second stops once the other has
    succeeded (scripts/workflow_gate.py), so the backup does nothing on a
    normal night. A gate job that failed outright leaves no answer, and the
    refresh still runs: a session never fetched loses its news for good."""
    gate = _job_text(DAILY_REFRESH, "gate")
    assert "python3 scripts/workflow_gate.py daily_refresh.yml" in gate
    assert re.search(
        r"^    outputs:\n      run: \$\{\{ steps.gate.outputs.run \}\}$", gate, re.M
    )
    refresh = _job_header(DAILY_REFRESH, "refresh-data")
    assert re.search(r"^    needs: gate$", refresh, re.M)
    assert re.search(
        r"^    if: \$\{\{ !cancelled\(\) && needs.gate.outputs.run != 'false' \}\}$",
        refresh,
        re.M,
    )


def test_every_workflow_runs_the_same_pinned_uv():
    """setup-uv installed the newest uv on every run, so a uv release could
    change the install or `uv run` under the refresh with nothing in the
    repository changing (full-diff review, 2026-11-12). Dependabot updates
    the action, not this; it is raised by hand, in every workflow at once."""
    versions = {}
    for workflow, step in _setup_uv_steps():
        found = re.search(r'^\s+version: "(\d+\.\d+\.\d+)"$', step, re.MULTILINE)
        assert found, f"{workflow}: setup-uv without an exact version"
        versions[found.group(1)] = workflow
    assert len(versions) == 1, versions


def test_the_finbert_model_is_cached_by_the_revision_the_code_pins():
    from quantflow.features.sentiment import FINBERT_REVISION

    cache = STEPS["Cache the FinBERT model"]
    assert "uses: actions/cache@" in cache
    assert "path: ~/.cache/huggingface" in cache
    assert FINBERT_REVISION in cache
    names = list(STEPS)
    assert names.index("Cache the FinBERT model") < names.index(SENTIMENT)


# An action named by a tag runs whatever code the tag points at when the job
# starts, and a tag can be moved; a commit is one version of the code for
# good. Each `uses:` names the full commit, with its release in the trailing
# comment Dependabot reads to propose updates (.github/dependabot.yml).
PINNED_ACTION = re.compile(
    r"uses: (?P<action>[\w.-]+/[\w./-]+)@(?P<commit>[0-9a-f]{40}) # v\d+\.\d+\.\d+$"
)


def test_every_action_is_pinned_to_a_full_commit_with_its_release():
    """Named by tags, the workflows ran whatever astral-sh/setup-uv's v5
    pointed at, in jobs holding the database password (the Checkpoint 6
    security review, 2026-11-11). And one commit per action everywhere, so
    no workflow is left on an older release."""
    commits: dict[str, set[str]] = {}
    for path in sorted(WORKFLOWS.glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        uses = re.findall(r"^\s*(?:- )?uses: .+$", text, re.MULTILINE)
        assert uses, f"{path.name}: no actions found"
        for line in uses:
            match = PINNED_ACTION.search(line.strip())
            assert match, f"{path.name}: not pinned to a commit: {line.strip()}"
            commits.setdefault(match["action"], set()).add(match["commit"])
    assert all(len(found) == 1 for found in commits.values()), commits


def _list_items(text):
    """Each YAML list item's text: from its "- " line through every line
    indented deeper (blank lines included), so a step whose uses: is not its
    first key is whole too."""
    lines = text.splitlines(keepends=True)
    items = []
    for i, line in enumerate(lines):
        marker = re.match(r"^( *)- ", line)
        if not marker:
            continue
        depth = len(marker.group(1))
        end = i + 1
        while end < len(lines) and (
            not lines[end].strip() or len(lines[end]) - len(lines[end].lstrip()) > depth
        ):
            end += 1
        items.append("".join(lines[i:end]))
    return items


def _setup_uv_steps():
    """(workflow, step text) for every astral-sh/setup-uv step."""
    return [
        (path.name, item)
        for path in sorted(WORKFLOWS.glob("*.yml"))
        for item in _list_items(path.read_text(encoding="utf-8"))
        if re.search(r"^\s*(?:- )?uses: astral-sh/setup-uv@", item, re.MULTILINE)
    ]


def test_setup_uv_still_prunes_the_cache_it_saves():
    """setup-uv v9 stopped pruning its cache before saving it (PR #24 took
    it to v10). uv.lock pins PyPI's torch with its CUDA libraries, so an
    unpruned cache could hold gigabytes of wheels PyPI serves as fast,
    against the repository's 10 GB of Actions cache, the FinBERT model's
    386 MB included. Pruned, it keeps what was built from source."""
    steps = _setup_uv_steps()
    assert len(steps) == 6, [name for name, _ in steps]
    caching = [(name, step) for name, step in steps if "enable-cache: true" in step]
    assert len(caching) == 5
    for name, step in caching:
        assert re.search(r"^\s+prune-cache: true$", step, re.MULTILINE), (name, step)


def test_no_workflow_says_its_actions_are_left_on_tags():
    """A note from before PR #23 said checkout stayed on a major-version tag;
    every action is pinned to a commit now (the test above)."""
    for path in sorted(WORKFLOWS.glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        assert "major-version tag" not in text, path.name


def test_dependabot_proposes_the_pinned_actions_updates_weekly():
    dependabot = (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    assert "package-ecosystem: github-actions" in dependabot
    assert re.search(r"^\s+interval: weekly$", dependabot, re.MULTILINE)


def test_dependabot_proposes_uv_lock_security_fixes_only():
    """Advisories in uv.lock arrive as Dependabot pull requests (owner,
    2026-12-01), and only those: a routine version bump could move a pinned
    numeric library and change the published figures. All of one run's fixes
    come in a single pull request."""
    dependabot = (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    uv = [item for item in _list_items(dependabot) if "package-ecosystem: uv" in item]
    assert len(uv) == 1, "no uv entry in .github/dependabot.yml"
    entry = uv[0]
    assert re.search(r"^\s+directory: /$", entry, re.MULTILINE)
    assert re.search(r"^\s+open-pull-requests-limit: 0$", entry, re.MULTILINE)
    assert re.search(r"^\s+applies-to: security-updates$", entry, re.MULTILINE)
    assert "target-branch" not in entry


def test_the_daily_refresh_no_longer_fetches_newsapi():
    """NewsAPI's free plan is for development and testing only; without the
    key the sentiment stage reads Yahoo's RSS feeds alone."""
    assert "NEWS_API_KEY" not in DAILY_REFRESH


AUDIT_WORKFLOW = WORKFLOWS / "dependency_audit.yml"


def test_the_daily_refresh_does_not_audit_dependencies():
    """A red daily refresh means a data problem, nothing else: the audit runs
    in its own workflow. In the refresh, a failed audit also failed the job,
    and actions/cache saves the FinBERT model only when the whole job
    succeeds."""
    assert "pip-audit" not in DAILY_REFRESH


def test_the_audit_workflow_audits_uv_lock_weekly_and_on_lock_changes():
    """A red audit means a dependency needs a security update. It runs weekly,
    for advisories published against versions already locked, and on every
    pull request that changes uv.lock, before the change merges."""
    audit = AUDIT_WORKFLOW.read_text(encoding="utf-8")
    cron = re.search(r"^  schedule:\n    - cron: '([^']+)'", audit, re.MULTILINE)
    assert cron, "no schedule"
    assert re.fullmatch(r"\d+ \d+ \* \* [0-6]", cron.group(1)), "not weekly"
    paths = re.search(
        r"^  pull_request:\n    paths:\n((?:      - .+\n)+)", audit, re.MULTILINE
    )
    assert paths, "no pull_request paths"
    assert "      - uv.lock\n" in paths.group(1)
    # The exact versions in uv.lock, nothing installed or resolved for it.
    assert "uv export --quiet --locked --extra dev" in audit
    assert "uvx pip-audit --requirement" in audit
    # pip-audit exits 1 on an advisory, which must fail the run.
    assert "continue-on-error" not in audit
    assert "secrets." not in audit
    assert re.search(r"^permissions:\n  contents: read$", audit, re.MULTILINE)


def _make_targets():
    phony = re.search(r"^\.PHONY:(.+)$", MAKEFILE, re.MULTILINE)
    assert phony, "no .PHONY line in the Makefile"
    return phony.group(1).split()


def test_make_help_lists_every_target():
    """make help is the list people read; a target missing from it is a
    target nobody finds."""
    helped = set(re.findall(r'@echo "  make (\S+)', MAKEFILE))
    targets = set(_make_targets()) - {"help"}
    assert targets <= helped, sorted(targets - helped)
    for target in targets:
        assert re.search(rf"^{re.escape(target)}:", MAKEFILE, re.MULTILINE), target


@pytest.mark.trending
def test_make_trending_runs_one_trending_run_with_an_optional_cap():
    body = MAKEFILE.split("\ntrending:\n", 1)[1].split("\n\n", 1)[0]
    assert "python -m quantflow.pipelines.trending" in body
    assert "$(if $(CAP),--cap $(CAP),)" in body


# ── The trending tier's workflow (docs/trending.md, section 12) ──────────────

TRENDING = (WORKFLOWS / "trending.yml").read_text(encoding="utf-8")


def _workflow_name(workflow):
    match = re.search(r"^name: (.+)$", workflow, re.MULTILINE)
    assert match, "no workflow name"
    return match.group(1).strip()


@pytest.mark.trending
def test_trending_starts_when_the_daily_refresh_completes_or_by_hand():
    """After the refresh, whatever its result, and never beside it; no
    schedule of its own, so it stops when the refresh's schedule does."""
    on = TRENDING.split("\non:\n", 1)[1].split("\n\n# ", 1)[0]
    assert re.search(r"^  workflow_run:\n", on, re.MULTILINE)
    workflows = re.search(r"^    workflows: \[\"([^\"]+)\"\]$", on, re.MULTILINE)
    assert workflows and workflows.group(1) == _workflow_name(DAILY_REFRESH)
    assert re.search(r"^    types: \[completed\]$", on, re.MULTILINE)
    assert re.search(r"^    branches: \[main\]$", on, re.MULTILINE)
    assert re.search(r"^  workflow_dispatch:$", on, re.MULTILINE)
    for trigger in ("schedule:", "pull_request", "push:"):
        assert trigger not in on, trigger


TRENDING_STEPS = _steps(TRENDING)


def _job_text(workflow, job):
    """One job's text: from its `  <job>:` line under `jobs:` to the next job
    or the comment above it."""
    jobs = "\n" + workflow.split("\njobs:\n", 1)[1]
    assert f"\n  {job}:\n" in jobs, f"no job {job}"
    body = jobs.split(f"\n  {job}:\n", 1)[1]
    return re.split(r"^  [\w-]+:$|^  # ", body, maxsplit=1, flags=re.MULTILINE)[0]


def _job_header(workflow, job):
    """A job's own keys: from its name to its first step."""
    return _job_text(workflow, job).split("\n    steps:\n", 1)[0]


@pytest.mark.trending
def test_trending_runs_only_for_this_repositorys_own_refreshes_or_by_hand():
    """A workflow_run event carries the triggering run's repository and
    event: the job runs for a refresh this repository scheduled or started
    by hand, never for one a fork's branch set off."""
    condition = re.search(
        r"^    if: >-\n((?:      .+\n)+)", _job_header(TRENDING, "gate"), re.M
    )
    assert condition, "the trending job has no if:"
    text = " ".join(condition.group(1).split())
    assert "github.event_name == 'workflow_dispatch'" in text
    assert (
        "github.event.workflow_run.head_repository.full_name == github.repository"
        in text
    )
    assert (
        """contains(fromJSON('["schedule", "workflow_dispatch"]'), """
        "github.event.workflow_run.event)"
    ) in text


@pytest.mark.trending
def test_trending_runs_once_a_session_through_its_gate():
    """Every refresh that completes starts the tier, the backup's included
    when it had nothing to do. The tier runs only when its own gate finds no
    trending run succeeded since the session's close; a gate skipped for a
    fork's refresh, or one that failed, skips it too."""
    gate = _job_text(TRENDING, "gate")
    assert "python3 scripts/workflow_gate.py trending.yml" in gate
    trending = _job_header(TRENDING, "trending")
    assert re.search(r"^    needs: gate$", trending, re.M)
    assert re.search(r"^    if: needs.gate.outputs.run == 'true'$", trending, re.M)


@pytest.mark.parametrize("name", ["daily_refresh.yml", "trending.yml"])
def test_each_gate_reads_runs_only_installs_nothing_and_holds_no_secret(name):
    """The gate is standard-library Python on the runner: no uv, no install,
    no database secret, and a checkout that keeps no token. Only its job may
    read the workflow's runs; every other job keeps contents: read alone."""
    workflow = (WORKFLOWS / name).read_text(encoding="utf-8")
    gate = _job_text(workflow, "gate")
    assert re.search(
        r"^    permissions:\n      actions: read\n      contents: read$", gate, re.M
    )
    assert "GH_TOKEN: ${{ github.token }}" in gate
    assert "secrets." not in gate
    assert "uv " not in gate
    assert "setup-uv" not in gate
    assert re.search(r"^          persist-credentials: false$", gate, re.M)
    assert re.search(r"^permissions:\n  contents: read\n\n", workflow, re.M)
    assert len(re.findall(r"^\s+actions: read$", workflow, re.M)) == 1


@pytest.mark.trending
def test_trending_gives_the_database_secrets_to_the_run_step_alone():
    """The write credentials are in no step but the one that writes: not in
    the job's env, where setup-uv, the cache and the test suite would see
    them too. The tests get CI's dummy password."""
    assert "secrets." not in _job_header(TRENDING, "trending")
    holding = [name for name, step in TRENDING_STEPS.items() if "secrets." in step]
    assert holding == ["Run the trending tier"]
    run = TRENDING_STEPS["Run the trending tier"]
    for name in ("DB_HOST", "DB_PORT", "DB_NAME"):
        assert f"{name}: ${{{{ secrets.{name} }}}}" in run, name
    assert "DB_PASSWORD: ci-not-a-real-password" in TRENDING_STEPS["Run tests"]


@pytest.mark.trending
def test_trending_logs_in_as_its_own_writer_never_as_the_refresh():
    """The daily refresh's login is postgres, which owns every table, the
    core's included, and which row-level security does not apply to. The
    tier's, quantflow_trending (sql/schema_roles.sql, steps 11 to 14), can
    write the five trending tables only: its own two secrets, on the same
    database."""
    run = TRENDING_STEPS["Run the trending tier"]
    assert "DB_USER: ${{ secrets.TRENDING_DB_USER }}" in run
    assert "DB_PASSWORD: ${{ secrets.TRENDING_DB_PASSWORD }}" in run
    assert "secrets.DB_USER" not in TRENDING
    assert "secrets.DB_PASSWORD" not in TRENDING


@pytest.mark.trending
def test_trending_checks_out_without_keeping_the_token():
    """Nothing here pushes: the clone's token is not left in .git/config for
    the steps after it."""
    checkout = TRENDING_STEPS["Checkout repository"]
    assert "uses: actions/checkout@" in checkout
    assert re.search(r"^\s+persist-credentials: false$", checkout, re.M)


@pytest.mark.trending
def test_trending_has_its_own_timeout_and_concurrency_group():
    assert re.search(r"^    timeout-minutes: 30$", TRENDING, re.MULTILINE)
    group = re.search(r"^  group: (\S+)$", TRENDING, re.MULTILINE)
    daily_group = re.search(r"^  group: (\S+)$", DAILY_REFRESH, re.MULTILINE)
    assert group and daily_group and group.group(1) != daily_group.group(1)
    assert "cancel-in-progress: false" in TRENDING
    assert re.search(r"^permissions:\n  contents: read$", TRENDING, re.MULTILINE)


@pytest.mark.trending
def test_trending_installs_locked_runs_every_offline_test_then_the_tier():
    positions = _step_order(
        TRENDING,
        LOCKED_INSTALL,
        'uv run pytest -m "not eval and not integration"',
        "uv run python -m quantflow.pipelines.trending",
    )
    assert positions == sorted(positions)
    assert _pytest_markers(TRENDING) == _pytest_markers(CI)


@pytest.mark.trending
def test_trending_runs_no_core_stage_and_the_refresh_runs_no_trending_one():
    for stage in (
        "quantflow.ingestion.yfinance_fetcher",
        "quantflow.ingestion.split_guard",
        "quantflow.features.indicators",
        "quantflow.features.anomalies",
        "quantflow.features.sentiment",
        "quantflow.pipelines.run_models",
        "quantflow.pipelines.backtest",
    ):
        assert stage not in TRENDING, stage
    assert "quantflow.pipelines.trending" not in DAILY_REFRESH
    assert "continue-on-error" not in TRENDING


@pytest.mark.trending
def test_trending_caches_finbert_by_the_revision_the_code_pins():
    from quantflow.features.sentiment import FINBERT_REVISION

    assert f"key: finbert-${{{{ runner.os }}}}-{FINBERT_REVISION}" in TRENDING


@pytest.mark.trending
def test_trending_tracks_the_core_tickers_and_pins_what_config_pins():
    """TRENDING_PINNED's default lives in config.py, .env.example and here;
    the core list here matches the refresh's and .env.example's."""
    from quantflow import config

    tickers = re.search(r"^\s*TICKERS:\s*(\S+)", TRENDING, re.MULTILINE)
    daily = re.search(r"^\s*TICKERS:\s*(\S+)", DAILY_REFRESH, re.MULTILINE)
    assert tickers and daily and tickers.group(1) == daily.group(1)
    pinned = re.search(r"^\s*TRENDING_PINNED:\s*(\S+)", TRENDING, re.MULTILINE)
    assert pinned and pinned.group(1) == config.DEFAULT_TRENDING_PINNED


def _trending_test_files():
    tests = ROOT / "tests"
    return sorted(
        path
        for path in tests.rglob("test_*.py")
        if "pytest.mark.trending" in path.read_text(encoding="utf-8")
        and path.name != "test_workflows.py"
    )


def _ticker_reads(source):
    """The lines of source that read TICKERS: as an attribute, a name, or an
    import. Setting it by name (monkeypatch.setattr) is not a read."""
    import ast

    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if (isinstance(node, ast.Attribute) and node.attr == "TICKERS")
        or (isinstance(node, ast.Name) and node.id == "TICKERS")
        or (
            isinstance(node, ast.ImportFrom)
            and any(alias.name == "TICKERS" for alias in node.names)
        )
    ]


@pytest.mark.trending
def test_no_trending_test_reads_the_tickers_from_config():
    """CI sets two tickers and the daily refresh eight: a trending test that
    read config.TICKERS could pass in one and fail in the other. Setting it
    in a test (monkeypatch, by name) is fine; reading it is not."""
    files = _trending_test_files()
    assert len(files) >= 5, files
    offenders = [
        f"{path.name}:{line}"
        for path in files
        for line in _ticker_reads(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


@pytest.mark.trending
def test_the_tickers_check_sees_a_read():
    """The same check, on reads it must see and a setting it must not, or
    the test above proves nothing."""
    for source in (
        "from quantflow.config import TICKERS\n",
        "from quantflow.config import DB_HOST, TICKERS\n",
        "x = config.TICKERS\n",
        "x = TICKERS\n",
    ):
        assert _ticker_reads(source), source
    assert not _ticker_reads('monkeypatch.setattr(config, "TICKERS", ["AAPL"])\n')
