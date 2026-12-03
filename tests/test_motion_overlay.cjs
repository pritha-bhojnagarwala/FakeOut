const test = require('node:test');
const assert = require('node:assert/strict');
const {visibleChecks, heatmapChecks, activeChecks, flaggedWindows, reviewStart, motionSegments, geometryAt, fitRect} = require('../app/motion-overlay.js');

test('insufficient and unavailable classifiers never enter the controls', () => {
  const checks = [{key:'eyes', status:'complete', score:0}, {key:'lips', status:'unavailable', score:null}, {key:'gaze', status:'insufficient_evidence', score:.7}];
  assert.deepEqual(visibleChecks(checks).map(c => c.key), ['eyes']);
});
test('highlights follow flagged windows and selected classifier', () => {
  const checks = [{key:'eyes', name:'Blinking', score:.9, intervals:[{start_seconds:2,end_seconds:3,score:.8}]}];
  assert.equal(activeChecks(checks, 1).length, 0);
  assert.equal(activeChecks(checks, 2.5)[0].intensity, .8);
  assert.equal(activeChecks(checks, 2.5, 'lips').length, 0);
});
test('tracking gaps are cleared rather than painting an unobserved face', () => {
  const face = {face:[.2,.2,.4,.5],left_eye:[.3,.3],right_eye:[.5,.3],mouth:[.4,.5],eye_width:.05,mouth_width:.1};
  assert.equal(geometryAt([{time:0,...face},{time:1,...face}], .5), null);
  const sample = geometryAt([{time:0,...face},{time:.04,...face,mouth:[.6,.5]}], .02);
  assert.ok(Math.abs(sample.mouth[0]-.5)<1e-9);
});
test('overlay coordinates respect portrait letterboxing', () => {
  assert.deepEqual(fitRect(600,400,200,400), {x:200,y:0,width:200,height:400});
  assert.equal(fitRect(600,400,0,0), null);
});
test('broad and audio checks remain available as scores but never paint a heatmap', () => {
  const checks=['blinking','lips','mouth_speech','gaze','shape','lip_audio'].map(key=>({key,status:'complete',score:.8}));
  assert.equal(visibleChecks(checks).length,6);
  assert.deepEqual(heatmapChecks(checks).map(c=>c.key),['blinking','lips','mouth_speech']);
});
test('timeline sections retain broad-check reasons and handle overlapping flags', () => {
  const checks=[{key:'shape',name:'Face shape',status:'complete',score:.8,intervals:[{start_seconds:1,end_seconds:4}]},
    {key:'lips',name:'Lips',status:'complete',score:.9,intervals:[{start_seconds:2,end_seconds:3}]},
    {key:'gaze',name:'Gaze',status:'unavailable',score:null,intervals:[{start_seconds:0,end_seconds:5}]}];
  assert.deepEqual(motionSegments(checks),[
    {start:1,end:2,names:['Face shape']},{start:2,end:3,names:['Face shape','Lips']},{start:3,end:4,names:['Face shape']}
  ]);
});
test('regional highlights require actual measured regional capabilities', () => {
  const checks=['boundary','expression','shape'].map(key=>({key,status:'complete',score:.8}));
  assert.deepEqual(heatmapChecks(checks),[]);
  assert.deepEqual(heatmapChecks(checks,['boundary','expression']).map(c=>c.key),['boundary','expression']);
});
test('clickable windows are sorted, deduplicated and clipped to video duration', () => {
  const intervals=[{start_seconds:4,end_seconds:9},{start_seconds:1,end_seconds:2},{start_seconds:1,end_seconds:2},{start_seconds:-1,end_seconds:2}];
  assert.deepEqual(flaggedWindows({intervals},5),[{start_seconds:1,end_seconds:2},{start_seconds:4,end_seconds:5}]);
});
test('measured contour sections interpolate without mixing region identities', () => {
  const base={face:[.1,.1,.5,.6],left_eye:[.2,.3],right_eye:[.5,.3],mouth:[.35,.5],eye_width:.1,mouth_width:.2};
  const samples=[{...base,time:0,boundary_regions:[{id:'0',strength:.2,points:[[.1,.1],[.2,.2]]}]},
    {...base,time:.04,boundary_regions:[{id:'0',strength:.8,points:[[.3,.1],[.4,.2]]}]}];
  const region=geometryAt(samples,.02).boundary_regions[0];
  assert.ok(Math.abs(region.strength-.5)<1e-9);
  assert.ok(Math.abs(region.points[0][0]-.2)<1e-9);
});
test('regional review can use the first measured frame without jumping outside the window', () => {
  const samples=[{time:0},{time:.12,boundary_regions:[{strength:.4}]}];
  assert.equal(reviewStart(samples,'boundary',{start_seconds:0,end_seconds:3}),.12);
  assert.equal(reviewStart(samples,'shape',{start_seconds:0,end_seconds:3}),0);
  assert.equal(reviewStart(samples,'boundary',{start_seconds:0,end_seconds:.1}),0);
});
