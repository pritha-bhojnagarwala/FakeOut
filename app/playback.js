(function(root){
  class VideoPlayback {
    constructor(player,status,options={}){
      this.player=player;this.status=status;
      this.fetch=options.fetch||root.fetch.bind(root);
      this.url=options.url||root.URL;
      this.wait=options.wait||(()=>new Promise(resolve=>setTimeout(resolve,750)));
      this.generation=0;this.objectUrl=null;this.file=null;this.preparing=false;
      player.addEventListener('error',()=>this.fallback());
      player.addEventListener('loadeddata',()=>{if(this.preparing)this.notice('');});
    }
    notice(text){this.status.textContent=text;this.status.hidden=!text;}
    select(file){
      this.generation++;this.abort?.abort();this.abort=new AbortController();
      this.player.pause();this.file=file;this.preparing=false;this.notice('');
      if(this.objectUrl)this.url.revokeObjectURL(this.objectUrl);
      this.objectUrl=null;this.player.removeAttribute('src');
      if(file){this.objectUrl=this.url.createObjectURL(file);this.player.src=this.objectUrl;}
      this.player.load();
    }
    async fallback(){
      if(!this.file||this.preparing)return;
      this.preparing=true;const generation=this.generation,file=this.file,signal=this.abort.signal;
      this.notice('Preparing video playback…');
      try{
        const response=await this.fetch('/api/preview?'+new URLSearchParams({filename:file.name}),{
          method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file,signal});
        const job=await response.json();if(!response.ok)throw new Error('Playback preparation failed');
        const deadline=Date.now()+660000;
        while(generation===this.generation&&Date.now()<deadline){
          const response=await this.fetch('/api/previews/'+job.id,{signal});
          const result=await response.json();
          if(!response.ok||result.status==='failed')throw new Error('Playback preparation failed');
          if(generation!==this.generation)return;
          if(result.status==='complete'){
            this.player.src=result.url;this.player.load();return;
          }
          await this.wait();
        }
        if(generation===this.generation)throw new Error('Playback preparation timed out');
      }catch(error){
        if(generation===this.generation&&!signal.aborted)this.notice('Video playback could not be prepared.');
      }
    }
  }
  if(typeof module==='object'&&module.exports)module.exports={VideoPlayback};
  else root.VideoPlayback=VideoPlayback;
})(typeof window!=='undefined'?window:globalThis);
