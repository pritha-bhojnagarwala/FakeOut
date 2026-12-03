"""Local spatial preview: standard-library HTTP server + existing inference CLI.

Run from the project root. The app has one analysis worker; training stays a
separate process. This initial local tool is not a public multi-user service.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlsplit
import uuid

if __package__:
    from .playback import PreviewStore, serve_video
else:
    from playback import PreviewStore, serve_video

PROJECT = Path(__file__).resolve().parents[1]
JOB_ID = re.compile(r'^[0-9a-f]{32}$')
EXTENSIONS = {'.mp4', '.mov', '.avi', '.webm', '.mkv'}


def branch_display_scores(data):
    """Show the selected branch used by an anchored model, keeping references."""
    if data.get('fusion',{}).get('model_id') in ('anchored_v1','experiments_v5'):
        for value in data.get('branches',{}).values():
            if value.get('pipeline_model_id')=='experiments_v5':continue
            if 'adapted_score' not in value:continue
            value['version_ensemble_score']=value.get('score')
            score=value['adapted_score'] if value['adapted_score'] is not None else value.get('reference_score')
            value['score']=score;value['status']='complete' if score is not None else 'insufficient_evidence'
            value['score_type']='selected improved branch score, with the original version retained as fusion reference'
            value['pipeline_model_id']='anchored_v1'
    shifted=data.get('recheck',{}).get('result')
    if shifted is not None:branch_display_scores(shifted)
    return data


class Application:
    def __init__(self, checkpoint, output, python=sys.executable, threads=1, max_bytes=250*1024**2, temporal_run=None, frequency_report=None, motion_model=None, lip_audio_model=None, fusion_model=None, improvement_model=None):
        self.checkpoint = Path(checkpoint).resolve()
        self.temporal_run = temporal_run
        self.frequency_report = frequency_report
        self.motion_model = motion_model
        self.lip_audio_model = lip_audio_model
        self.improvement_model = Path(improvement_model).resolve() if improvement_model else None
        self.pipeline_module = 'src.predict_improved'
        self.pipeline_model_id = 'improve_v4'
        if self.improvement_model is not None:
            candidate=json.loads(self.improvement_model.read_text())
            formats={'improved_pipeline_v4':'src.predict_improved','retention_pipeline_v1':'src.predict_retention',
                     'anchored_pipeline_v1':'src.predict_anchored','five_experiments_pipeline_v5':'src.predict_experiments5'}
            if candidate.get('format') not in formats or not candidate.get('eligible_for_deployment'):
                raise ValueError('Improved pipeline did not pass validation deployment checks')
            self.pipeline_module=formats[candidate['format']]
            self.pipeline_model_id=candidate['model_id']
        self.fusion = None
        if fusion_model is not None and self.improvement_model is None:
            if str(PROJECT) not in sys.path:
                sys.path.insert(0, str(PROJECT))
            from src.fusion import FusionPredictor
            self.fusion = FusionPredictor(fusion_model, {
                'spatial': self.checkpoint,
                'temporal': Path(temporal_run)/'best.pt' if temporal_run else None,
                'frequency': frequency_report, 'motion': motion_model})
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.previews = PreviewStore(self.output/'previews')
        self.python, self.threads, self.max_bytes = str(python), threads, max_bytes
        self.jobs, self.lock = {}, threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1)

    def is_ready(self):
        return self.checkpoint.is_file()

    def reserve(self, extension):
        with self.lock:
            if any(j['status'] in {'uploading', 'queued', 'analyzing'} for j in self.jobs.values()):
                return None
            key = uuid.uuid4().hex
            folder = self.output / key
            folder.mkdir()
            self.jobs[key] = {'id': key, 'status': 'uploading', 'extension': extension}
            return key

    def update(self, key, **values):
        with self.lock:
            self.jobs[key].update(values)

    def snapshot(self, key):
        with self.lock:
            job = self.jobs.get(key)
            return dict(job) if job else None

    def analyze(self, key):
        job = self.snapshot(key)
        folder = self.output / key
        self.update(key, status='analyzing')
        try:
            with (folder / 'inference.log').open('w') as log:
                options = job.get('sampling_options', {})
                command = [self.python, '-u', '-m', self.pipeline_module if self.improvement_model else 'src.predict_spatial',
                           '--video', str(folder / ('video' + job['extension'])),
                           '--checkpoint', str(self.checkpoint), '--output', str(folder / 'result.json'),
                           '--device', 'cpu', '--threads', str(self.threads)]
                if self.improvement_model is not None:
                    command.extend(['--improvement-model',str(self.improvement_model)])
                if self.temporal_run is not None:
                    command.extend(['--temporal-run', str(self.temporal_run)])
                if self.frequency_report is not None:
                    command.extend(['--frequency-report', str(self.frequency_report)])
                if self.motion_model is not None:
                    command.extend(['--motion-model', str(self.motion_model)])
                if self.lip_audio_model is not None:
                    command.extend(['--lip-audio-model', str(self.lip_audio_model)])
                for name, value in options.items():
                    if value is True:
                        command.append('--' + name)
                    else:
                        command.extend(['--' + name, str(value)])
                result = subprocess.run(command, cwd=PROJECT,
                           stdout=log, stderr=subprocess.STDOUT, timeout=900)
            if result.returncode:
                raise ValueError('Inference failed')
            data = json.loads((folder / 'result.json').read_text())
            if data.get('schema_version') != 1 or 'processing_status' not in data:
                raise ValueError('Unexpected inference schema')
            if self.fusion is not None:
                self.fusion.attach(data)
            branch_display_scores(data)
            # Display geometry is deliberately separate from the frozen scorer.
            # A visualization failure must not discard a completed assessment.
            checks=data.get('branches',{}).get('motion',{}).get('classifiers',[])
            overlay={'schema_version':1,'status':'no_flags' if any(c.get('status')=='complete' for c in checks) else 'unavailable','samples':[]}
            if self.motion_model is not None and any(c.get('intervals') for c in checks):
                try:
                    with (folder/'inference.log').open('a') as log:
                        visual=subprocess.run([self.python,'-u','-m','src.motion_overlay',
                            '--video',str(folder/('video'+job['extension'])),
                            '--model',str(self.motion_model),'--output',str(folder/'motion_overlay.json')],
                            cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,timeout=180)
                    if visual.returncode:raise ValueError('Overlay geometry unavailable')
                    overlay=json.loads((folder/'motion_overlay.json').read_text())
                except Exception:
                    overlay={'schema_version':1,'status':'unavailable','samples':[]}
            data['motion_overlay']=overlay
            temporary=folder/'display_result.tmp'
            temporary.write_text(json.dumps(data,allow_nan=False))
            temporary.replace(folder/'result.json')
            self.update(key, status='complete', result=data)
        except Exception:
            self.update(key, status='failed', error='This video could not be analyzed. Check that it is a readable, supported video and try again.')

    def close(self):
        self.executor.shutdown(wait=True)
        self.previews.close()


def handler_for(app):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, value):
            body = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/':
                body = (Path(__file__).parent / 'index.html').read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers(); self.wfile.write(body)
                return
            if path in {'/motion-overlay.js', '/fusion-view.js', '/playback.js'}:
                body=(Path(__file__).parent/path.lstrip('/')).read_bytes()
                self.send_response(200)
                self.send_header('Content-Type','text/javascript; charset=utf-8')
                self.send_header('Content-Length',str(len(body)))
                self.send_header('Cache-Control','no-cache')
                self.end_headers();self.wfile.write(body)
                return
            if path == '/api/health':
                if not app.is_ready():
                    return self.send_json(503, {'status': 'unavailable'})
                return self.send_json(200, {'status': 'ready', 'max_upload_bytes': app.max_bytes,
                                      'analysis_device': 'cpu', 'fusion_ready': app.fusion is not None or app.improvement_model is not None,
                                      'model_id': app.pipeline_model_id if app.improvement_model else 'fusion_v1' if app.fusion else 'spatial'})
            parts = path.strip('/').split('/')
            if len(parts) in {3,4} and parts[:2] == ['api','previews'] and JOB_ID.fullmatch(parts[2]):
                job=app.previews.snapshot(parts[2])
                if not job:return self.send_json(404, {'error':'Video not found'})
                if len(parts)==3:return self.send_json(200,job)
                if parts[3]=='video' and job['status']=='complete':
                    return serve_video(self,app.previews.output/parts[2]/'preview.mp4')
            if len(parts) in {3, 4} and parts[:2] == ['api', 'jobs'] and JOB_ID.fullmatch(parts[2]):
                job = app.snapshot(parts[2])
                if not job:
                    return self.send_json(404, {'error': 'Analysis not found'})
                if len(parts) == 3:
                    return self.send_json(200, job)
                if parts[3] == 'result' and job['status'] == 'complete':
                    return self.send_json(200, job['result'])
            self.send_json(404, {'error': 'Not found'})

        def do_HEAD(self):
            parts=urlsplit(self.path).path.strip('/').split('/')
            if len(parts)==4 and parts[:2]==['api','previews'] and JOB_ID.fullmatch(parts[2]) and parts[3]=='video':
                job=app.previews.snapshot(parts[2])
                if job and job['status']=='complete':
                    return serve_video(self,app.previews.output/parts[2]/'preview.mp4',head=True)
            self.send_error(404)

        def do_POST(self):
            parsed = urlsplit(self.path)
            is_preview = parsed.path == '/api/preview'
            if parsed.path not in {'/api/analyze','/api/preview'}:
                return self.send_json(404, {'error': 'Not found'})
            if not is_preview and not app.is_ready():
                self.close_connection = True
                return self.send_json(503, {'error': 'Video analysis is currently unavailable.'})
            try:
                query = parse_qs(parsed.query, max_num_fields=7)
                name = query.get('filename', [''])[0]
                options = {}
                for key, default in [('interval', 1), ('start-offset', 0)]:
                    value = float(query.get(key, [default])[0])
                    if not math.isfinite(value) or (key == 'interval' and value not in (.25, .5, 1)) or value < 0:
                        raise ValueError('Invalid sampling setting')
                    options[key] = value
                if 'fps-override' in query:
                    value = float(query['fps-override'][0])
                    if not math.isfinite(value) or not 1 <= value <= 240:
                        raise ValueError('FPS must be between 1 and 240')
                    options['fps-override'] = value
                if query.get('recheck') == ['true']:
                    options['recheck'] = True
                    index = int(query.get('recheck-index', ['1'])[0])
                    if not 1 <= index <= 1000000:
                        raise ValueError('Invalid recheck index')
                    options['recheck-index'] = index
                extension = Path(name).suffix.lower()
                length = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                return self.send_json(400, {'error': 'Invalid upload metadata'})
            if extension not in EXTENSIONS:
                return self.send_json(415, {'error': 'Choose an MP4, MOV, AVI, WebM, or MKV video'})
            if not 0 < length <= app.max_bytes:
                self.close_connection = True
                return self.send_json(413, {'error': 'Video must be nonempty and at most 250 MB'})
            store = app.previews if is_preview else app
            key = store.reserve(extension)
            if key is None:
                self.close_connection = True
                return self.send_json(409, {'error': 'Another video is being prepared. Wait for it to finish.' if is_preview else 'Another video is being analyzed. Wait for it to finish.'})
            try:
                remaining = length
                with (store.output / key / ('video' + extension)).open('xb') as stream:
                    while remaining:
                        chunk = self.rfile.read(min(1024*1024, remaining))
                        if not chunk:
                            raise ValueError('Incomplete upload')
                        stream.write(chunk); remaining -= len(chunk)
                if is_preview:
                    store.update(key,status='queued')
                    store.executor.submit(store.prepare,key)
                else:
                    app.update(key, status='queued', sampling_options=options)
                    app.executor.submit(app.analyze, key)
                self.send_json(202, {'id': key, 'status': 'queued'})
            except Exception:
                store.update(key, status='failed', error='Upload was interrupted. Please try again.')
                self.send_json(400, {'error': 'Upload was interrupted'})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=PROJECT/'runs/spatial_threshold_final_v1/layer4_finetuned_thresholded.pt')
    parser.add_argument('--temporal-run', type=Path)
    parser.add_argument('--frequency-report', type=Path)
    parser.add_argument('--motion-model', type=Path)
    parser.add_argument('--lip-audio-model', type=Path)
    parser.add_argument('--fusion-model', type=Path)
    parser.add_argument('--improvement-model', type=Path)
    parser.add_argument('--output', type=Path, default=PROJECT/'runs/app_preview')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    app = Application(args.checkpoint, args.output, args.python, temporal_run=args.temporal_run,
                      frequency_report=args.frequency_report, motion_model=args.motion_model, lip_audio_model=args.lip_audio_model,
                      fusion_model=args.fusion_model, improvement_model=args.improvement_model)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(app))
    print(f'FakeOut spatial preview: http://127.0.0.1:{args.port}', flush=True)
    if not app.is_ready():
        print(f'Validated spatial checkpoint missing: {app.checkpoint}', file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close(); app.close()


if __name__ == '__main__':
    main()
