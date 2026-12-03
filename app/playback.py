"""Browser-compatible playback copies; originals remain inference inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import threading
import uuid


class PreviewStore:
    def __init__(self, output):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.jobs, self.lock = {}, threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1)

    def reserve(self, extension):
        with self.lock:
            if any(j['status'] in {'uploading', 'queued', 'preparing'} for j in self.jobs.values()):
                return None
            key = uuid.uuid4().hex
            (self.output/key).mkdir()
            self.jobs[key] = {'id': key, 'status': 'uploading', 'extension': extension}
            return key

    def update(self, key, **values):
        with self.lock:self.jobs[key].update(values)

    def snapshot(self, key):
        with self.lock:
            job = self.jobs.get(key)
            if job is None and re.fullmatch(r'[0-9a-f]{32}',key) and (self.output/key/'preview.mp4').is_file():
                job={'id':key,'status':'complete','url':f'/api/previews/{key}/video'}
                self.jobs[key]=job
            return dict(job) if job else None

    def prepare(self, key):
        self.update(key, status='preparing')
        folder = self.output/key
        try:
            ffmpeg = shutil.which('ffmpeg')
            if not ffmpeg:raise RuntimeError('Playback encoder unavailable')
            source = folder/('video'+self.snapshot(key)['extension'])
            temporary = folder/'preview.part.mp4'
            command = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
                       '-i', str(source), '-map', '0:v:0', '-map', '0:a:0?', '-sn', '-dn',
                       '-vf', "scale='min(1280,iw)':'min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                       '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
                       '-threads', '2', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', str(temporary)]
            with (folder/'playback.log').open('w') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=600, check=True)
            temporary.replace(folder/'preview.mp4')
            self.update(key, status='complete', url=f'/api/previews/{key}/video')
        except Exception:
            self.update(key, status='failed', error='This video could not be prepared for playback.')

    def close(self):
        self.executor.shutdown(wait=True)


def byte_range(header, size):
    if not header:return 0, size-1, False
    match = re.fullmatch(r'bytes=(\d*)-(\d*)', header.strip())
    if not match or not size:raise ValueError('Invalid range')
    first, last = match.groups()
    if not first:
        if not last or int(last) <= 0:raise ValueError('Invalid suffix')
        return max(0,size-int(last)), size-1, True
    start = int(first); end = min(int(last),size-1) if last else size-1
    if start >= size or start > end:raise ValueError('Unsatisfiable range')
    return start, end, True


def serve_video(handler, path, head=False):
    if not path.is_file():
        handler.send_error(404); return
    size = path.stat().st_size
    try:start,end,partial = byte_range(handler.headers.get('Range'),size)
    except ValueError:
        handler.send_response(416); handler.send_header('Content-Range',f'bytes */{size}')
        handler.send_header('Content-Length','0'); handler.end_headers(); return
    handler.send_response(206 if partial else 200)
    handler.send_header('Content-Type','video/mp4')
    handler.send_header('Accept-Ranges','bytes')
    handler.send_header('Content-Length',str(end-start+1))
    handler.send_header('Cache-Control','private, max-age=3600')
    if partial:handler.send_header('Content-Range',f'bytes {start}-{end}/{size}')
    handler.end_headers()
    if head:return
    try:
        with path.open('rb') as stream:
            stream.seek(start); remaining=end-start+1
            while remaining:
                chunk=stream.read(min(256*1024,remaining))
                if not chunk:break
                handler.wfile.write(chunk);remaining-=len(chunk)
    except (BrokenPipeError,ConnectionResetError):pass
