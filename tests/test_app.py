"""HTTP boundary checks; browser verification separately uses real inference."""
import json
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from http.server import ThreadingHTTPServer

from app.server import Application, handler_for


@pytest.fixture
def service(tmp_path):
    checkpoint = tmp_path/'checkpoint.pt'
    checkpoint.write_bytes(b'boundary tests do not run inference')
    app = Application(checkpoint, tmp_path/'jobs', max_bytes=16)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield app, f'http://127.0.0.1:{server.server_port}'
    server.shutdown(); server.server_close(); app.close(); thread.join()


def test_health_and_unknown_analysis(service):
    _, base = service
    assert json.load(urlopen(base+'/api/health'))['status'] == 'ready'
    with pytest.raises(HTTPError) as e:
        urlopen(base+'/api/jobs/'+'0'*32)
    assert e.value.code == 404


@pytest.mark.parametrize('name,body,status', [('payload.exe', b'abc', 415), ('a.mp4', b'x'*17, 413), ('a.mp4', b'', 413)])
def test_invalid_uploads_are_rejected_without_analysis(service, name, body, status):
    app, base = service
    request = Request(base+'/api/analyze?filename='+name, data=body, method='POST')
    with pytest.raises(HTTPError) as e:
        urlopen(request)
    assert e.value.code == status
    assert app.jobs == {}


def test_busy_analysis_is_not_queued_behind_another_upload(service):
    app, base = service
    key = app.reserve('.mp4')
    assert key and app.reserve('.avi') is None
    with pytest.raises(HTTPError) as e:
        urlopen(Request(base+'/api/analyze?filename=a.mp4', data=b'abc', method='POST'))
    assert e.value.code == 409


def test_result_download_is_the_same_structured_inference_object(service):
    app, base = service
    key = app.reserve('.mp4')
    result = {'schema_version': 1, 'processing_status': 'no_usable_faces',
              'prediction': 'inconclusive', 'spatial_score': None, 'frames': []}
    app.update(key, status='complete', result=result)
    assert json.load(urlopen(base+'/api/jobs/'+key+'/result')) == result
    assert json.load(urlopen(base+'/api/jobs/'+key))['result'] == result
