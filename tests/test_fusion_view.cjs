const test=require('node:test');
const assert=require('node:assert/strict');
const view=require('../app/fusion-view.js');

test('headline follows fusion even when spatial disagrees',()=>{
  const result=view.assessment({prediction:'manipulated',spatial_score:.95,fusion:{status:'complete',score:.2,prediction:'authentic'}});
  assert.equal(result.prediction,'authentic');assert.equal(result.score,.2);assert.equal(result.label,'fusion score');
});
test('unavailable fusion is never replaced by an apparently confident spatial headline',()=>{
  const result=view.assessment({prediction:'manipulated',spatial_score:.95,fusion:{status:'insufficient_evidence',score:null}});
  assert.equal(result.prediction,'inconclusive');assert.equal(result.score,null);
});
test('legacy results retain a correctly labelled spatial score',()=>{
  const result=view.assessment({prediction:'authentic',spatial_score:.2});
  assert.equal(result.label,'spatial score');assert.equal(result.combined,false);
});
test('uncertain assessments keep the score without presenting a confident verdict',()=>{
  const result=view.assessment({fusion:{status:'complete',score:.54,prediction:'inconclusive',uncertainty:{status:'uncertain'}}});
  assert.equal(result.prediction,'inconclusive');assert.equal(result.score,.54);assert.equal(result.uncertain,true);
});
test('an invalid uncertain score is still unavailable',()=>{
  const result=view.assessment({fusion:{status:'complete',score:NaN,prediction:'inconclusive',uncertainty:{status:'uncertain'}}});
  assert.equal(result.score,null);
});
