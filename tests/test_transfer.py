from collections import defaultdict
import numpy as np

from src.transfer_common import weights,cutoff,metrics
from src.prepare_transfer import source_keys


def test_conservative_source_keys_include_both_possible_originals():
    assert source_keys('Celeb-synthesis/id2_id17_0003.mp4')==['id2_0003','id17_0003']
    assert source_keys('Celeb-real/id17_0003.mp4')==['id17_0003']


def test_domain_class_weights_are_independent_of_frames_and_domain_size():
    rows=[]
    for domain,methods in [('FF++',['Deepfakes','Face2Face','FaceSwap','NeuralTextures']),('Celeb-DF',['Celeb-DF'])]:
        for label in (0,1):
            for method in methods if label else ['youtube']:
                for i in range(3 if domain=='FF++' else 1):
                    v={'video_id':f'{domain}:{label}:{method}:{i}','domain':domain,'label':label,'manipulation_type':method}
                    rows.extend([v]*(i+1))
    rows.extend([{'video_id':'lav:one','domain':'LAV-DF','label':0,'manipulation_type':'youtube'}]*7)
    mass=weights(rows)/len(rows);total=defaultdict(float)
    for r,w in zip(rows,mass):total[r['label'],r['domain']]+=w
    assert np.isclose(sum(v for (label,_),v in total.items() if label==0),.5)
    assert np.isclose(total[1,'FF++'],.25) and np.isclose(total[1,'Celeb-DF'],.25)
    assert all(np.isclose(total[0,d],1/6) for d in ('FF++','Celeb-DF','LAV-DF'))


def test_one_global_cutoff_holds_each_domain_false_positive_budget():
    rows=[{'domain':domain,'label':0,'score':offset+i/100,'video_id':f'{domain}:{i}'} for domain,offset in [('a',0.),('b',.5)] for i in range(20)]
    threshold,by_domain=cutoff(rows,.1)
    assert threshold==max(by_domain.values())
    for domain in ('a','b'):
        scores=[r['score'] for r in rows if r['domain']==domain]
        assert sum(s>=threshold for s in scores)/len(scores)<=.1
