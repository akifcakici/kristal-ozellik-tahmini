from types import SimpleNamespace
from unittest.mock import Mock
from contextlib import nullcontext
import json
import pytest

import overnight_confirmation_guard as guard


def test_only_transport_exit_is_retried():
    assert guard.classify_exit(0) == 'complete'
    assert guard.classify_exit(75) == 'transport'
    for code in (1, 2, -1073741819): assert guard.classify_exit(code) == 'fatal'


def test_sleep_request_is_restored_after_error(monkeypatch):
    calls = []; monkeypatch.setattr(guard, 'execution_state', calls.append)
    with pytest.raises(RuntimeError):
        with guard.keep_awake(): raise RuntimeError('unit interruption')
    assert calls == [0x80000001, 0x80000000]


def test_stall_monitor_stops_only_the_owned_child(monkeypatch):
    process = SimpleNamespace(poll=lambda: None, pid=1234)
    ticks = iter([0., 0., 61.]); stop = Mock()
    monkeypatch.setattr(guard, 'progress_summary', lambda: {})
    result = guard.monitor(process, 'unit.log', 1000., 60., clock=lambda: next(ticks),
        sleep=lambda n: None, fingerprint=lambda: (), stop=stop, status=lambda **k: None)
    assert result == 'stalled'; stop.assert_called_once_with(process)


def test_real_progress_resets_stall_timer(monkeypatch):
    polls = iter([None, None, 75]); process = SimpleNamespace(poll=lambda: next(polls), pid=1234, returncode=75)
    ticks = iter([0., 0., 61.]); fingerprints = iter([(), (), ('new-checkpoint',)])
    stop = Mock(); monkeypatch.setattr(guard, 'progress_summary', lambda: {})
    result = guard.monitor(process, 'unit.log', 1000., 60., clock=lambda: next(ticks), sleep=lambda n: None,
        fingerprint=lambda: next(fingerprints), stop=stop, status=lambda **k: None)
    assert result == 'transport'; stop.assert_not_called()


def test_deadline_preserves_checkpoints_and_stops_child(monkeypatch):
    process = SimpleNamespace(poll=lambda: None, pid=1234); ticks = iter([0., 100.]); stop = Mock()
    result = guard.monitor(process, 'unit.log', 90., 1000., clock=lambda: next(ticks), sleep=lambda n: None,
        fingerprint=lambda: (), stop=stop, status=lambda **k: None)
    assert result == 'deadline'; stop.assert_called_once_with(process)


def test_complete_requires_committed_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, 'STUDY', tmp_path)
    assert not guard.verify_complete()
    report = tmp_path/'report.md'; report.write_text('unit fixture', encoding='utf-8')
    receipt = {'artifacts': {str(report): guard.digest(report)}, 'target_checkpoints': {}}
    (tmp_path/'score_commit.json').write_text(json.dumps(receipt), encoding='utf-8')
    assert guard.verify_complete()
    report.write_text('changed', encoding='utf-8')
    with pytest.raises(ValueError, match='integrity'): guard.verify_complete()


def configure_supervisor_fixture(tmp_path, monkeypatch):
    study = tmp_path/'study'; study.mkdir(); (study/'protocol.json').write_text('{}', encoding='utf-8')
    monkeypatch.setattr(guard, 'STUDY', study)
    monkeypatch.setattr(guard, 'MAINTENANCE', tmp_path/'maintenance')
    monkeypatch.setattr(guard, 'keep_awake', nullcontext)
    monkeypatch.setattr(guard.time, 'monotonic', lambda: 1000.)
    monkeypatch.setattr(guard, 'progress_summary', lambda: {})
    statuses = []; monkeypatch.setattr(guard, 'write_status', lambda **kw: statuses.append(kw))
    return statuses


def test_full_supervisor_resumes_transport_errors_without_editing_protocol(tmp_path, monkeypatch):
    statuses = configure_supervisor_fixture(tmp_path, monkeypatch)
    children = [SimpleNamespace(returncode=75), SimpleNamespace(returncode=75), SimpleNamespace(returncode=0)]
    launch = Mock(side_effect=children); monkeypatch.setattr(guard.subprocess, 'Popen', launch)
    monkeypatch.setattr(guard, 'verify_complete', Mock(side_effect=[False, False, False, True]))
    monkeypatch.setattr(guard, 'monitor', Mock(side_effect=['transport', 'transport', 'complete']))
    delays = []; monkeypatch.setattr(guard.time, 'sleep', delays.append)
    assert guard.supervise(hours=1) == 0
    assert launch.call_count == 3 and delays == [60, 120]
    assert (guard.STUDY/'protocol.json').read_text(encoding='utf-8') == '{}'
    assert statuses[-1]['status'] == 'complete'


def test_full_supervisor_does_not_retry_a_program_or_integrity_error(tmp_path, monkeypatch):
    statuses = configure_supervisor_fixture(tmp_path, monkeypatch)
    launch = Mock(return_value=SimpleNamespace(returncode=1)); monkeypatch.setattr(guard.subprocess, 'Popen', launch)
    monkeypatch.setattr(guard, 'verify_complete', lambda: False)
    monkeypatch.setattr(guard, 'monitor', lambda *args: 'fatal')
    sleep = Mock(); monkeypatch.setattr(guard.time, 'sleep', sleep)
    assert guard.supervise(hours=1) == 1
    assert launch.call_count == 1; sleep.assert_not_called()
    assert statuses[-1]['status'] == 'stopped_error'
