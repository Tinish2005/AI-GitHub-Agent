from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired

import pytest

from backend.agent import runtime_fixture_check as mod
from backend.agent.runtime_fixture_check import TrustedFixtureTestCheck, FIXTURE_PATH, GOOD, BAD, ORIGINAL
from backend.agent.validation_checks import default_checks
from backend.agent.validation_runner import run_checks


def put(root, code=GOOD):
    (root / FIXTURE_PATH).write_bytes(code.encode())


def test_public_default_never_executes(tmp_path, monkeypatch):
    put(tmp_path)
    monkeypatch.setattr(mod.subprocess, 'run', lambda *a, **kw: pytest.fail('must not execute'))
    assert default_checks()[3].run(tmp_path, (FIXTURE_PATH,)).status == 'skipped'
    assert TrustedFixtureTestCheck().run(tmp_path, (FIXTURE_PATH,)).status == 'skipped'


@pytest.mark.parametrize('changed', [(), ('other.py',), (FIXTURE_PATH, 'other.py'), ('../calculator.py',)])
def test_only_exact_fixture_path(tmp_path, changed, monkeypatch):
    put(tmp_path)
    monkeypatch.setattr(mod.subprocess, 'run', lambda *a, **kw: pytest.fail('must not execute'))
    assert TrustedFixtureTestCheck(enabled=True).run(tmp_path, changed).status == 'unavailable'


@pytest.mark.parametrize('code', ['raise RuntimeError("must not execute")\n', GOOD + '\n', 'x' * 4097])
def test_unknown_content_never_runs(tmp_path, code, monkeypatch):
    put(tmp_path, code)
    monkeypatch.setattr(mod.subprocess, 'run', lambda *a, **kw: pytest.fail('must not execute'))
    assert TrustedFixtureTestCheck(enabled=True).run(tmp_path, (FIXTURE_PATH,)).status == 'unavailable'


def test_missing_fixture(tmp_path):
    assert TrustedFixtureTestCheck(enabled=True).run(tmp_path, (FIXTURE_PATH,)).status == 'unavailable'


def test_symlink_rejected(tmp_path):
    other = tmp_path / 'other.py'
    other.write_bytes(GOOD.encode())
    try:
        (tmp_path / FIXTURE_PATH).symlink_to(other)
    except OSError:
        pytest.skip('Symlink creation unavailable')
    assert TrustedFixtureTestCheck(enabled=True).run(tmp_path, (FIXTURE_PATH,)).status == 'unavailable'


@pytest.mark.parametrize('code,status', [(GOOD, 'passed'), (BAD, 'failed'), (ORIGINAL, 'failed')])
def test_real_pytest(tmp_path, code, status):
    put(tmp_path, code)
    result = run_checks((TrustedFixtureTestCheck(enabled=True),), tmp_path, (FIXTURE_PATH,))[0]
    assert result.status == status, result.message


def test_invocation_is_fixed_and_environment_filtered(tmp_path, monkeypatch):
    put(tmp_path, GOOD.replace('\n', '\r\n'))
    monkeypatch.setenv('GEMINI_API_KEY', 'secret')
    monkeypatch.setenv('PYTEST_ADDOPTS', '--bad-option')
    paths = []
    def fake(cmd, **kw):
        assert cmd[:4] == [mod.sys.executable, '-I', '-m', 'pytest']
        assert '--noconftest' in cmd and '--import-mode=importlib' in cmd
        assert kw['cwd'] != tmp_path and kw['shell'] is False
        assert kw['timeout'] == mod.TIMEOUT_SECONDS
        assert 'GEMINI_API_KEY' not in kw['env'] and 'PYTEST_ADDOPTS' not in kw['env']
        assert kw['env']['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] == '1'
        assert Path(cmd[-1]).read_bytes() == (GOOD + '\n' + mod.TEST_SOURCE).encode()
        paths.append(kw['cwd'])
        return CompletedProcess(cmd, 0)
    monkeypatch.setattr(mod.subprocess, 'run', fake)
    assert TrustedFixtureTestCheck(enabled=True).run(tmp_path, (FIXTURE_PATH,)).passed
    assert not paths[0].exists()


@pytest.mark.parametrize('failure,status', [(TimeoutExpired('secret', 1), 'timeout'), (FileNotFoundError('secret'), 'unavailable'), (RuntimeError('secret'), 'error')])
def test_process_failure(tmp_path, failure, status, monkeypatch):
    put(tmp_path)
    def fake(*a, **kw):
        raise failure
    monkeypatch.setattr(mod.subprocess, 'run', fake)
    result = run_checks((TrustedFixtureTestCheck(enabled=True),), tmp_path, (FIXTURE_PATH,))[0]
    assert result.status == status and 'secret' not in result.message


@pytest.mark.parametrize('code', [2, 3, 4, 5, -9])
def test_non_test_exit_codes(tmp_path, code, monkeypatch):
    put(tmp_path)
    monkeypatch.setattr(mod.subprocess, 'run', lambda *a, **kw: CompletedProcess(a[0], code, stdout=b'secret'))
    result = run_checks((TrustedFixtureTestCheck(enabled=True),), tmp_path, (FIXTURE_PATH,))[0]
    assert result.status == 'error' and 'secret' not in result.message


def test_missing_pytest(tmp_path, monkeypatch):
    put(tmp_path)
    monkeypatch.setattr(mod.importlib.util, 'find_spec', lambda name: None)
    result = run_checks((TrustedFixtureTestCheck(enabled=True),), tmp_path, (FIXTURE_PATH,))[0]
    assert result.status == 'unavailable'
