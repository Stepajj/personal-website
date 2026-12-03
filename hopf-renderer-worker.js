importScripts('digit-models.js','hopf-renderer-core.js');
let renderer=null;
let statsTimer=0;
self.onmessage=event=>{
  const data=event.data||{};
  try{
    if(data.type==='init'){
      renderer=self.createHopfRenderer(data.canvas,self.HOPF_DIGIT_MODELS,data.rendererOptions);
      if(!renderer.ready)throw new Error('WebGL renderer initialization failed');
      renderer.resize(data.width,data.height,data.pixelRatio);
      renderer.start();
      if(data.rendererOptions&&data.rendererOptions.performanceStats){if(statsTimer)clearInterval(statsTimer);statsTimer=setInterval(()=>{if(renderer)self.postMessage({type:'perf',stats:renderer.getStats()});},2000);}
      self.postMessage({type:'ready'});
    }else if(!renderer)return;
    else if(data.type==='resize')renderer.resize(data.width,data.height,data.pixelRatio);
    else if(data.type==='pointer')renderer.setPointer(data.x,data.y,data.active);
    else if(data.type==='toggle')self.postMessage({type:'matte',value:renderer.toggleMatteMode()});
    else if(data.type==='visibility')renderer.setVisible(data.visible);
  }catch(error){self.postMessage({type:'error',message:error&&error.message||String(error)});}
};
