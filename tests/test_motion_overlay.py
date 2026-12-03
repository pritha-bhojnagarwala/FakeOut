import json
from types import SimpleNamespace
import numpy as np
import pytest
from app.server import Application
from src.motion_overlay import anchors
from src.motion_overlay_regions import expression_regions,regional_difference,normalize_regions,EXPRESSION_REGIONS


def test_anchors_use_normalized_video_coordinates():
    face=np.zeros((478,3));face[:,:2]=[100,100]
    face[33,:2]=[80,70];face[133,:2]=[100,70]
    face[362,:2]=[140,70];face[263,:2]=[160,70]
    for i in (61,291,13,14):face[i,:2]=[120,140]
    value=anchors(face,240,200)
    assert value['left_eye']==[.375,.35]
    assert value['right_eye']==[.625,.35]
    assert value['mouth']==[.5,.7]


def test_expression_measurement_removes_global_similarity_motion():
    previous=np.random.default_rng(3).normal(size=(478,3))*20+100
    angle=.15;rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    current=previous.copy();current[:,:2]=previous[:,:2]@rotation*1.2+[8,12]
    regions=expression_regions(previous,current,300,300,.04)
    assert max(r['magnitude'] for r in regions)<1e-8
    current[EXPRESSION_REGIONS['mouth'],1]+=4
    measured={r['id']:r['magnitude'] for r in expression_regions(previous,current,300,300,.04)}
    assert measured['mouth']>.1 and measured['left_brow']<1e-8


def test_boundary_measurement_rejects_shared_translation():
    flow=np.full((20,20,2),3,dtype='float32');rim=np.zeros((20,20),dtype=bool);rim[2:10,2:8]=True
    surround=np.zeros_like(rim);surround[2:10,10:16]=True;arc=np.ones_like(rim)
    assert regional_difference(flow,rim,surround,arc,100,.1)==0
    flow[rim,0]+=6
    assert regional_difference(flow,rim,surround,arc,100,.1)==pytest.approx(.6)


def test_quiet_regions_are_not_amplified_into_strong_highlights():
    samples=[{'boundary_regions':[{'magnitude':0.}],'expression_regions':[{'magnitude':0.00001}]}]
    assert set(normalize_regions(samples))=={'boundary','expression'}
    assert samples[0]['boundary_regions'][0]['strength']==0
    assert samples[0]['expression_regions'][0]['strength']<.001


@pytest.mark.parametrize('overlay_success',[True,False])
def test_display_geometry_never_changes_predictions(tmp_path,monkeypatch,overlay_success):
    app=Application(tmp_path/'weights.pt',tmp_path/'jobs',motion_model=tmp_path/'motion.json')
    key=app.reserve('.mp4');folder=app.output/key
    result={'schema_version':1,'processing_status':'complete','spatial_score':.32,
        'branches':{'motion':{'score':.41,'classifiers':[{'key':'blinking','status':'complete','score':.9,
        'intervals':[{'start_seconds':0,'end_seconds':2,'score':.9}]}]}}}
    def execute(command,**kwargs):
        if 'src.predict_spatial' in command:(folder/'result.json').write_text(json.dumps(result))
        else:
            if not overlay_success:return SimpleNamespace(returncode=1)
            (folder/'motion_overlay.json').write_text(json.dumps({'status':'ready','samples':[{'time':0}]}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr('app.server.subprocess.run',execute)
    app.analyze(key);job=app.snapshot(key);app.close()
    assert job['status']=='complete'
    assert job['result']['spatial_score']==result['spatial_score']
    assert job['result']['branches']==result['branches']
    assert job['result']['motion_overlay']['status']==('ready' if overlay_success else 'unavailable')
