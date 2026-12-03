"""Read split LAV-DF archives without creating a second joined archive."""
import bisect
import io
import json
from pathlib import Path, PurePosixPath
import zipfile


class SplitArchive(io.RawIOBase):
    def __init__(self, parts):
        super().__init__()
        self.parts = list(parts)
        self.ends = []
        total = 0
        for part in self.parts:
            total += part.stat().st_size
            self.ends.append(total)
        self.position = 0
        self.stream = None
        self.part_index = None

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        target = offset if whence == 0 else self.position+offset if whence == 1 else self.ends[-1]+offset
        if target < 0:
            raise ValueError('Negative archive seek')
        self.position = target
        return target

    def read(self, size=-1):
        remaining = max(0, self.ends[-1]-self.position) if size < 0 else size
        chunks = []
        while remaining and self.position < self.ends[-1]:
            index = bisect.bisect_right(self.ends, self.position)
            start = self.ends[index-1] if index else 0
            if self.part_index != index:
                if self.stream is not None:
                    self.stream.close()
                self.stream = self.parts[index].open('rb')
                self.part_index = index
            self.stream.seek(self.position-start)
            chunk = self.stream.read(min(remaining, self.ends[index]-self.position))
            if not chunk:
                raise IOError('Truncated split archive')
            chunks.append(chunk)
            remaining -= len(chunk)
            self.position += len(chunk)
        return b''.join(chunks)

    def close(self):
        if self.stream is not None:
            self.stream.close()
        super().close()


def inspect_archive(root):
    root = Path(root)
    parts = sorted((root/'archives').glob('LAV-DF.zip.[0-9][0-9][0-9]'))
    if [p.name for p in parts] != [f'LAV-DF.zip.{i:03d}' for i in range(1, 25)]:
        raise ValueError('All 24 complete archive parts are required')
    with SplitArchive(parts) as stream, zipfile.ZipFile(stream) as archive:
        names = archive.namelist()
        metadata = [name for name in names if PurePosixPath(name).name == 'metadata.min.json']
        if len(metadata) != 1:
            raise ValueError(f'Expected one metadata file, found {metadata}')
        info = archive.getinfo(metadata[0])
        if info.file_size > 200*1024**2:
            raise ValueError('Metadata is unexpectedly large')
        rows = json.loads(archive.read(info))
        return {'metadata_name': metadata[0], 'rows': rows, 'files': names}


if __name__ == '__main__':
    import sys
    result = inspect_archive(Path(sys.argv[1]))
    from collections import Counter
    print('Entries',len(result['files']))
    print('Metadata',result['metadata_name'],'rows',len(result['rows']))
    print('Splits',dict(Counter(r['split'] for r in result['rows'])))
    print('Example',result['rows'][0])
