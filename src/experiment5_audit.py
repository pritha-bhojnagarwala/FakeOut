"""Exact crop-duplicate separation audit for the new dense observations."""
import hashlib,json
import numpy as np
from .experiment5_common import RUN,PARENT,initialize
from .experiment5_dense import paths
from .full_ffpp import digest,write_json


def ensure_audit():
    m=initialize();path=RUN/'dense_split_audit.json'
    if path.exists():
        result=json.loads(path.read_text())
        assert result['manifest_sha256']==digest(PARENT/'manifest.json')
        assert result['dense_config_sha256']==digest(RUN/'dense/config.json')
        assert result['videos']==len(m['videos'])
    else:
        assert (RUN/'dense/complete.json').exists();seen={};cross={};frames=0;repeated=0;conflicts=0
        for number,v in enumerate(m['videos'],1):
            p=paths(v);r=json.loads(p.with_suffix('.json').read_text())
            assert r['video']==v and digest(p.with_suffix('.npz'))==r['arrays_sha256']
            with np.load(p.with_suffix('.npz'),allow_pickle=False) as a:
                blob=a['jpeg'];offsets=a['offsets']
                for i in range(len(offsets)-1):
                    sha=hashlib.sha256(blob[offsets[i]:offsets[i+1]].tobytes()).hexdigest();frames+=1
                    owner=(v['partition'],v['domain'],v['group_id'],v['video_id'],v['label'])
                    if sha in seen:
                        previous=seen[sha];repeated+=1
                        if previous[0]!=owner[0]:cross.setdefault(sha,[previous,owner])
                        if previous[4]!=owner[4]:conflicts+=1
                    else:seen[sha]=owner
            if number%2000==0:print('Dense separation audit',number,'/',len(m['videos']),flush=True)
        result={'videos':len(m['videos']),'observed_crops':frames,'unique_jpeg_crops':len(seen),'repeated_crops':repeated,
            'cross_partition_duplicate_crops':len(cross),'cross_partition_examples':list(cross.values())[:30],
            'inherited_video_label_conflicts':conflicts,'manifest_sha256':digest(PARENT/'manifest.json'),
            'dense_config_sha256':digest(RUN/'dense/config.json'),'source_sha256':digest(__file__),
            'note':'Overlapping windows can repeat observations. Labels describe videos, not verified manipulated pixels.'}
        write_json(path,result)
    assert result['cross_partition_duplicate_crops']==0,'Exact dense crops cross development partitions; investigate before training.'
    return result


if __name__=='__main__':print(ensure_audit())
