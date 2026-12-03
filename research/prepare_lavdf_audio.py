"""Extract genuine training/development speech clips from the official archive."""
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile
import zlib

from .full_ffpp import digest, write_json
from .lavdf_data import SplitArchive


def main():
    root = Path('data/lavdf')
    metadata = json.loads((root/'metadata.min.json').read_text())
    selected = [v for v in metadata if v['split'] in ('train', 'dev') and v['n_fakes'] == 0
                and not v['modify_video'] and not v['modify_audio']]
    ids = {v['file']: v for v in metadata}
    if len(ids) != len(metadata):
        raise ValueError('Duplicate file IDs')
    for row in metadata:
        if PurePosixPath(row['file']).parts[0] != row['split']:
            raise ValueError('Split metadata disagrees with path')
        if row['original'] is not None and ids[row['original']]['split'] != row['split']:
            raise ValueError('Original-source leakage across splits')
    if {s for v in selected for s in [v['split']]} != {'train', 'dev'}:
        raise ValueError('Missing training or development set')
    parts = sorted((root/'archives').glob('LAV-DF.zip.[0-9][0-9][0-9]'))
    if len(parts) != 24:
        raise ValueError('All 24 archive parts must be complete')
    for part in parts:
        if digest(part) != part.with_suffix(part.suffix+'.sha256').read_text().strip():
            raise ValueError('Archive checksum mismatch')
    raw = (root/'raw').resolve()
    raw.mkdir(exist_ok=True)
    with SplitArchive(parts) as stream, zipfile.ZipFile(stream) as archive:
        for i, row in enumerate(selected, 1):
            name = row['file']
            relative = PurePosixPath(name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe video path')
            destination = raw/name
            info = archive.getinfo('LAV-DF/'+name)
            if info.file_size > 100*1024**2:
                raise ValueError('Unexpectedly large clip')
            if destination.exists():
                if destination.stat().st_size != info.file_size or zlib.crc32(destination.read_bytes()) != info.CRC:
                    raise ValueError('Existing clip differs from archive')
            else:
                destination.parent.mkdir(exist_ok=True)
                pending = destination.with_suffix('.mp4.part')
                with archive.open(info) as source, pending.open('wb') as output:
                    shutil.copyfileobj(source, output)
                if pending.stat().st_size != info.file_size:
                    raise ValueError('Truncated extraction')
                pending.replace(destination)
            if i % 1000 == 0:
                print('Prepared speech clips', i, '/', len(selected), flush=True)
    write_json(root/'speech_protocol.json', {
        'source': 'Official LAV-DF, user-provided Google Drive archive',
        'metadata_sha256': digest(root/'metadata.min.json'),
        'selection': 'All genuine train/dev clips, with official split boundaries preserved',
        'target': 'Controlled audio/video timing mismatch, not general manipulation label',
        'videos': selected,
    })
    print('Prepared', len(selected), 'genuine speech clips', flush=True)


if __name__ == '__main__':
    main()
