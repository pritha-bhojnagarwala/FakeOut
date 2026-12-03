"""Descriptive regional motion for review overlays, separate from classifiers."""
import cv2
import numpy as np
from .motion import CONTOUR

EXPRESSION_REGIONS={
    'left_brow':[70,63,105,66,107], 'right_brow':[336,296,334,293,300],
    'left_eye':[33,160,158,133,153,144], 'right_eye':[362,385,387,263,373,380],
    'mouth':[61,40,37,0,267,270,291,321,314,17,84,91],
}
STABLE=[1,4,6,168,197,195,5,98,327,234,454]


def expression_regions(previous,current,width,height,elapsed):
    """Remove a fitted global 2D similarity transform before local measurement."""
    a,b=previous[STABLE,:2],current[STABLE,:2]
    ac,bc=a.mean(0),b.mean(0);a=a-ac;b=b-bc
    if np.sum(a*a)<1e-6:return []
    u,_,vt=np.linalg.svd(a.T@b);rotation=u@vt
    if np.linalg.det(rotation)<0:u[:,-1]*=-1;rotation=u@vt
    scale=np.sum((a@rotation)*b)/np.sum(a*a)
    predicted=(previous[:,:2]-ac)@rotation*scale+bc
    residual=current[:,:2]-predicted
    residual-=np.median(residual[STABLE],axis=0)
    eye_distance=max(float(np.linalg.norm(current[33,:2]-current[263,:2])),1.)
    regions=[]
    for key,indices in EXPRESSION_REGIONS.items():
        points=current[indices,:2];low,high=points.min(0),points.max(0);center=points.mean(0)
        radii=np.maximum((high-low)*.8,[eye_distance*.13,eye_distance*.08])
        magnitude=float(np.mean(np.linalg.norm(residual[indices],axis=1))/eye_distance/max(elapsed,1e-6))
        regions.append({'id':key,'center':(center/[width,height]).round(6).tolist(),
            'radius':(radii/[width,height]).round(6).tolist(),'magnitude':magnitude})
    return regions


def regional_difference(flow,rim,surround,arc,scale,elapsed):
    inside=rim&arc;outside=surround&arc
    if inside.sum()<8 or outside.sum()<8:return None
    a,b=np.median(flow[inside],axis=0),np.median(flow[outside],axis=0)
    return float(np.linalg.norm(a-b)/max(scale,1.)/max(elapsed,1e-6))


def boundary_regions(previous,current,face,elapsed):
    """Compare optical flow just inside/outside each observed contour arc."""
    h,w=current.shape;low=np.floor(face[CONTOUR,:2].min(0)).astype(int)-24
    high=np.ceil(face[CONTOUR,:2].max(0)).astype(int)+25
    x0,y0=np.maximum(low,0);x1,y1=np.minimum(high,[w,h])
    if x1-x0<16 or y1-y0<16:return []
    flow=cv2.calcOpticalFlowFarneback(previous[y0:y1,x0:x1],current[y0:y1,x0:x1],None,.5,3,15,3,5,1.2,0)
    contour=face[CONTOUR,:2].copy();contour-=[x0,y0]
    mask=np.zeros(flow.shape[:2],dtype='uint8');cv2.fillConvexPoly(mask,cv2.convexHull(contour.astype('int32')),1)
    kernel=np.ones((9,9),dtype='uint8');rim=(mask-cv2.erode(mask,kernel)).astype(bool)
    surround=(cv2.dilate(mask,kernel)-mask).astype(bool)
    distance=np.linalg.norm(face[33,:2]-face[263,:2]);regions=[]
    for i,ids in enumerate(np.array_split(np.arange(len(CONTOUR)),6)):
        ids=np.r_[ids,(ids[-1]+1)%len(CONTOUR)]
        arc=np.zeros(mask.shape,dtype='uint8');cv2.polylines(arc,[contour[ids].astype('int32')],False,1,16)
        magnitude=regional_difference(flow,rim,surround,arc.astype(bool),distance,elapsed)
        if magnitude is None:continue
        regions.append({'id':str(i),'magnitude':magnitude,
            'points':(face[np.asarray(CONTOUR)[ids],:2]/[w,h]).round(6).tolist()})
    return regions


def normalize_regions(samples):
    """Relative display scale only; this is never a manipulation probability."""
    capabilities=[]
    for field,capability in [('boundary_regions','boundary'),('expression_regions','expression')]:
        values=[r['magnitude'] for s in samples for r in s.get(field,[])]
        if not values:continue
        reference=max(float(np.quantile(values,.9)),.03)
        for sample in samples:
            for region in sample.get(field,[]):
                region['strength']=round(float(np.clip(region['magnitude']/reference,0,1)),4)
                region['magnitude']=round(region['magnitude'],6)
        capabilities.append(capability)
    return capabilities
