const test=require('node:test');
const assert=require('node:assert/strict');
const {VideoPlayback}=require('../app/playback.js');

function fixture(fetch){
  const events={};const player={src:'',addEventListener:(name,fn)=>events[name]=fn,pause(){},load(){},removeAttribute(){this.src='';}};
  const status={hidden:true,textContent:''},revoked=[];
  const control=new VideoPlayback(player,status,{fetch,url:{createObjectURL:f=>'blob:'+f.name,revokeObjectURL:u=>revoked.push(u)},wait:async()=>{}});
  return {control,player,status,events,revoked};
}
test('supported original plays locally without uploading a preview',()=>{
  const {control,player,status}=fixture(()=>{throw new Error('No upload expected');});
  control.select({name:'original.mp4'});assert.equal(player.src,'blob:original.mp4');assert.equal(status.hidden,true);
});
test('unsupported video switches to prepared copy without replacing original file',async()=>{
  const file={name:'original.mov'},calls=[];
  const f=fixture(async(url,options)=>{calls.push([url,options]);return {ok:true,json:async()=>url.startsWith('/api/preview?')?{id:'preview'}:{status:'complete',url:'/api/previews/preview/video'}};});
  f.control.select(file);await f.control.fallback();
  assert.equal(f.control.file,file);assert.equal(calls[0][1].body,file);assert.equal(f.player.src,'/api/previews/preview/video');
  f.events.loadeddata();assert.equal(f.status.hidden,true);
});
test('late conversion cannot replace a newly selected video',async()=>{
  let release;const pending=new Promise(resolve=>release=resolve);
  const f=fixture(async()=>{await pending;return {ok:true,json:async()=>({id:'old'})};});
  f.control.select({name:'old.mov'});const result=f.control.fallback();
  f.control.select({name:'new.mp4'});release();await result;
  assert.equal(f.player.src,'blob:new.mp4');assert.deepEqual(f.revoked,['blob:old.mov']);
});
