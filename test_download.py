from pathlib import Path

import pytest
import requests

import prepare_data


def test_rate_limit_waits_for_server_window_then_retries(monkeypatch, tmp_path):
    responses = []
    for code in [429, 200]:
        response = requests.Response()
        response.status_code = code
        response._content = b'test payload'
        response.headers['RateLimit'] = '"resolvers";r=0;t=12'
        responses.append(response)
    delays = []
    monkeypatch.setattr(prepare_data, 'RAW', tmp_path)
    monkeypatch.setattr(prepare_data.requests, 'get', lambda *a, **k: responses.pop(0))
    monkeypatch.setattr(prepare_data.time, 'sleep', delays.append)
    path = prepare_data.fetch('records100/test.dat')
    assert path.read_bytes() == b'test payload'
    assert delays == [13.0]
    assert not responses


def test_existing_download_does_not_request_network(monkeypatch, tmp_path):
    path = tmp_path / 'ptb' / 'existing.dat'
    path.parent.mkdir()
    path.write_bytes(b'existing')
    monkeypatch.setattr(prepare_data, 'RAW', tmp_path)
    monkeypatch.setattr(prepare_data.requests, 'get', lambda *a, **k: pytest.fail('unexpected download'))
    assert prepare_data.fetch('existing.dat') == path


def test_hash_mismatch_is_not_silently_accepted(tmp_path):
    path = tmp_path / 'file.dat'
    path.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        prepare_data.verify(path, '0' * 64)


def test_archive_index_combines_both_saved_mirror_roots():
    prefix = prepare_data.EXT_PREFIX
    path1, path2 = 'WFDBRecords/01/010/JS00001.hea', 'WFDBRecords/01/010/JS00002.mat'
    index = prepare_data.archive_index([prefix + path1, 'physionet.org/' + prefix + path2,
                                       '__MACOSX/' + prefix + path1,
                                       prefix + 'WFDBRecords/../unsafe.hea'])
    assert index[path1] == prefix + path1
    assert index[path2] == 'physionet.org/' + prefix + path2
    assert len(index) == 2
