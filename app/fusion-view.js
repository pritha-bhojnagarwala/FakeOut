(function(root){
  function assessment(data){
    const fusion=data.fusion;
    const valid=value=>typeof value==='number'&&Number.isFinite(value)&&value>=0&&value<=1;
    if(fusion){
      const uncertain=fusion.status==='complete'&&fusion.prediction==='inconclusive'&&fusion.uncertainty?.status==='uncertain';
      const ready=fusion.status==='complete'&&valid(fusion.score)&&(['authentic','manipulated'].includes(fusion.prediction)||uncertain);
      return {prediction:ready?fusion.prediction:'inconclusive',score:ready?fusion.score:null,label:'fusion score',combined:true,uncertain};
    }
    return {prediction:data.prediction,score:valid(data.spatial_score)?data.spatial_score:null,label:'spatial score',combined:false};
  }
  const api={assessment};
  if(typeof module==='object'&&module.exports)module.exports=api;
  else root.FusionView=api;
})(typeof window!=='undefined'?window:globalThis);
