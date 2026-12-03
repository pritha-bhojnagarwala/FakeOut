"""HTTP video ranges and a real playback conversion independent of inference."""
import json
from pathlib import Path
import shutil
import subprocess
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from http.server import ThreadingHTTPServer
import pytest

from app.playback import PreviewStore, byte_range
from app.server import Application, handler_for


@pytest.mark.parametrize('header,expected',[(None,(0,9,False)),('bytes=2-4',(2,4,True)),
    ('bytes=7-',(7,9,True)),('bytes=-3',(7,9,True)),('bytes=0-500',(0,9,True))])
def test_byte_ranges(header,expected):
    assert byte_range(header,10)==expected


@pytest.mark.parametrize('header',['bytes=10-','bytes=7-2','bytes=-0','bytes=','bytes=0-1,4-5','garbage'])
def test_invalid_ranges(header):
    with pytest.raises(ValueError):byte_range(header,10)


@pytest.fixture
def service(tmp_path):
    cp=tmp_path/'checkpoint.pt';cp.write_bytes(b'fixture')
    app=Application(cp,tmp_path/'jobs',max_bytes=16)
    key=app.previews.reserve('.mp4')
    (app.previews.output/key/'preview.mp4').write_bytes(b'0123456789')
    app.previews.update(key,status='complete',url=f'/api/previews/{key}/video')
    server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(app));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    yield app,f'http://127.0.0.1:{server.server_port}',key
    server.shutdown();server.server_close();app.close();thread.join()


def test_browser_seeking_and_head(service):
    _,base,key=service;url=base+f'/api/previews/{key}/video'
    with urlopen(Request(url,headers={'Range':'bytes=2-4'})) as response:
        assert response.status==206 and response.read()==b'234'
        assert response.headers['Content-Range']=='bytes 2-4/10'
        assert response.headers['Content-Type']=='video/mp4'
    with urlopen(Request(url,method='HEAD')) as response:
        assert response.headers['Content-Length']=='10' and response.read()==b''
    with pytest.raises(HTTPError) as error:urlopen(Request(url,headers={'Range':'bytes=10-'}))
    assert error.value.code==416


def test_preview_upload_never_starts_analysis(service):
    app,base,_=service
    # Keep uploaded bytes pending so the test can inspect routing without conversion.
    app.previews.prepare=lambda key:None
    response=json.load(urlopen(Request(base+'/api/preview?filename=clip.mov',data=b'source-bytes',method='POST')))
    assert app.jobs=={}
    p=app.previews.output/response['id']/'video.mov'
    assert p.read_bytes()==b'source-bytes'
    with pytest.raises(HTTPError) as error:urlopen(Request(base+'/api/preview?filename=bad.exe',data=b'abc',method='POST'))
    assert error.value.code==415


def test_prepared_video_survives_service_restart(tmp_path):
    store=PreviewStore(tmp_path);key=store.reserve('.mp4')
    (tmp_path/key/'preview.mp4').write_bytes(b'prepared video')
    store.close();restarted=PreviewStore(tmp_path)
    assert restarted.snapshot(key)['status']=='complete'
    assert restarted.snapshot('../outside') is None
    restarted.close()


def test_real_mpeg4_conversion_preserves_source_audio_and_duration(tmp_path):
    if not shutil.which('ffmpeg'):pytest.skip('ffmpeg required for playback conversion')
    store=PreviewStore(tmp_path/'previews');key=store.reserve('.mp4')
    source=store.output/key/'video.mp4'
    subprocess.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','testsrc2=size=160x100:rate=15',
                    '-f','lavfi','-i','sine=frequency=440:sample_rate=44100','-t','1.2','-c:v','mpeg4','-c:a','aac',str(source)],check=True)
    original=source.read_bytes();store.prepare(key)
    assert store.snapshot(key)['status']=='complete' and source.read_bytes()==original
    preview=source.with_name('preview.mp4')
    r=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(preview)],text=True))
    video=next(s for s in r['streams'] if s['codec_type']=='video')
    assert video['codec_name']=='h264' and video['pix_fmt']=='yuv420p'
    assert any(s['codec_name']=='aac' for s in r['streams'])
    assert abs(float(r['format']['duration'])-1.2)<.15
    store.close()
