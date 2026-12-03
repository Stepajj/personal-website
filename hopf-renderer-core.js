globalThis.createHopfRenderer = function(canvas, digitSources, options) {
    'use strict';
    options=options||{};
    const displayGl=canvas.getContext('webgl',{alpha:false,antialias:true,depth:true,powerPreference:'high-performance'});
    const sourceCanvas=typeof document==='undefined'?new OffscreenCanvas(1,1):document.createElement('canvas');
    const sourceAttributes={alpha:true,antialias:true,depth:true,stencil:false,premultipliedAlpha:false,preserveDrawingBuffer:false,powerPreference:'high-performance'};
    // WebGL2 lets us read the source image through a pixel-pack buffer without
    // making the worker wait for the GPU at every frame.
    const sourceGl=sourceCanvas.getContext('webgl2',sourceAttributes)||sourceCanvas.getContext('webgl',sourceAttributes);
    const sourceWebGL2=!!sourceGl&&typeof sourceGl.fenceSync==='function'&&typeof sourceGl.getBufferSubData==='function';
    // Outer loops stay silver-white; the inner three layers separate into deep
    // space blue, steel blue, and ice blue so the core reads as distinct bands.
    const palette=[[.16,.28,.46],[.36,.54,.75],[.66,.79,.93],[.88,.92,.98],[.96,.98,1],[1,1,1]];
    const glyphRamp=' .,:;!+*ox%#@';
    const rampToDigit=[0,1,7,4,1,7,2,0,3,5,6,9,8];
    const sourceQuality=options.sourceQuality==='original'?'original':'optimized';
    const bandCount=palette.length,etaRows=5,fibersPerRow=10,along=sourceQuality==='original'?120:96,around=sourceQuality==='original'?10:8;
    const fiberCount=bandCount*etaRows*fibersPerRow,verticesPerFiber=along*around;
    const vertexCount=fiberCount*verticesPerFiber,indicesPerFiber=along*around*6,indexCount=fiberCount*indicesPerFiber;
    const strideFloats=10,strideBytes=strideFloats*4;let mesh=new Float32Array(vertexCount*strideFloats);
    const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
    const symbolReduction=Number.isFinite(options.symbolReduction)?clamp(options.symbolReduction,0,.8):.30;
    const glyphScale=Number.isFinite(options.glyphScale)?clamp(options.glyphScale,.5,2):1.30;
    const cellSpacingScale=1/Math.sqrt(1-symbolReduction);
    const dot3=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
    function norm3(x,y,z){const n=Math.hypot(x,y,z)||1;return[x/n,y/n,z/n];}
    function cross3(ax,ay,az,bx,by,bz){return[ay*bz-az*by,az*bx-ax*bz,ax*by-ay*bx];}
    let maxRadius=0,fiberNumber=0;
    // The full-resolution hidden source mesh remains available through sourceQuality=original.
    // Its pixels are sampled to decide which visible digit model belongs in each cell.
    for(let band=0;band<bandCount;band++) for(let row=0;row<etaRows;row++){
      const baseZ=.76-1.52*(band+(row+.5)/etaRows)/bandCount,eta=.5*Math.acos(baseZ),c=Math.cos(eta),s=Math.sin(eta);
      for(let f=0;f<fibersPerRow;f++){
        const delta=2*Math.PI*(f+(row%2)*.5+band*.13)/fibersPerRow,centers=new Float64Array(along*3);
        for(let i=0;i<along;i++){const t=2*Math.PI*i/along,z1r=c*Math.cos(t+delta),z1i=c*Math.sin(t+delta),z2r=s*Math.cos(t),z2i=s*Math.sin(t),den=1-z2i,q=i*3;centers[q]=z1r/den;centers[q+1]=z1i/den;centers[q+2]=z2r/den;}
        const q0=0,q1=Math.floor(along/3)*3,q2=Math.floor(2*along/3)*3,p0x=centers[q0],p0y=centers[q0+1],p0z=centers[q0+2];
        const ux=centers[q1]-p0x,uy=centers[q1+1]-p0y,uz=centers[q1+2]-p0z,vx=centers[q2]-p0x,vy=centers[q2+1]-p0y,vz=centers[q2+2]-p0z;
        const nRaw=cross3(ux,uy,uz,vx,vy,vz),n2=Math.max(1e-18,dot3(nRaw,nRaw)),vCrossN=cross3(vx,vy,vz,...nRaw),nCrossU=cross3(...nRaw,ux,uy,uz),u2=ux*ux+uy*uy+uz*uz,v2=vx*vx+vy*vy+vz*vz,inv=1/(2*n2);
        const cx=p0x+(u2*vCrossN[0]+v2*nCrossU[0])*inv,cy=p0y+(u2*vCrossN[1]+v2*nCrossU[1])*inv,cz=p0z+(u2*vCrossN[2]+v2*nCrossU[2])*inv,plane=norm3(...nRaw);
        let circleRadius=0;for(let i=0;i<along;i++){const q=i*3;circleRadius+=Math.hypot(centers[q]-cx,centers[q+1]-cy,centers[q+2]-cz);}circleRadius/=along;
        const tubeRadius=clamp(.066+.011*Math.sqrt(circleRadius),.072,.122),baseVertex=fiberNumber*verticesPerFiber,color=palette[band];
        for(let i=0;i<along;i++){
          const q=i*3;let rx=centers[q]-cx,ry=centers[q+1]-cy,rz=centers[q+2]-cz,planePart=rx*plane[0]+ry*plane[1]+rz*plane[2];
          rx-=plane[0]*planePart;ry-=plane[1]*planePart;rz-=plane[2]*planePart;const radial=norm3(rx,ry,rz);
          for(let j=0;j<around;j++){
            const a=2*Math.PI*j/around,ca=Math.cos(a),sa=Math.sin(a),nx=radial[0]*ca+plane[0]*sa,ny=radial[1]*ca+plane[1]*sa,nz=radial[2]*ca+plane[2]*sa,vi=baseVertex+i*around+j,o=vi*strideFloats;
            mesh[o]=centers[q]+tubeRadius*nx;mesh[o+1]=centers[q+1]+tubeRadius*ny;mesh[o+2]=centers[q+2]+tubeRadius*nz;
            mesh[o+3]=nx;mesh[o+4]=ny;mesh[o+5]=nz;mesh[o+6]=color[0];mesh[o+7]=color[1];mesh[o+8]=color[2];mesh[o+9]=band/(bandCount-1);maxRadius=Math.max(maxRadius,Math.hypot(mesh[o],mesh[o+1],mesh[o+2]));
          }
        }fiberNumber++;
      }
    }
    const localIndices=new Uint16Array(indicesPerFiber);let ip=0;
    for(let i=0;i<along;i++){const ni=(i+1)%along;for(let j=0;j<around;j++){const nj=(j+1)%around,a=i*around+j,b=ni*around+j,c=ni*around+nj,d=i*around+nj;localIndices[ip++]=a;localIndices[ip++]=b;localIndices[ip++]=c;localIndices[ip++]=a;localIndices[ip++]=c;localIndices[ip++]=d;}}
    const camera=maxRadius*3.35,light=norm3(-.48,.72,.96),sampleX=3,sampleY=5;
    const poseX=.14,poseY=.32,poseCa=Math.cos(poseX),poseSa=Math.sin(poseX),poseCb=Math.cos(poseY),poseSb=Math.sin(poseY);
    let angleX=-.46,angleY=.62,angleZ=.12,W=1,H=1,dpr=1,cols=0,rows=0,fontSize=9,cellW=5.6,cellH=9.4,sourceW=0,sourceH=0,pixels=new Uint8Array(4);
    let lastTime=0,lastRender=0,lastSourceRender=0,rafId=0,renderTimer=0,visible=true,displayRate=60,renderInterval=1000/60;const animationInterval=1000/60;
    let slowFrameStreak=0,stableFrameStreak=0,gpuSlowStreak=0,gpuStableStreak=0,lastDisplayRateChange=0;
    let sourceRate=sourceWebGL2?15:8,sourceRateMin=8,sourceRateMax=15,sourceBacklogCount=0,lastSourceRecovery=0,frameDtAverage=1/60;
    const requestFrame=globalThis.requestAnimationFrame?globalThis.requestAnimationFrame.bind(globalThis):(callback=>setTimeout(()=>callback(performance.now()),34));
    const cancelFrame=globalThis.cancelAnimationFrame?globalThis.cancelAnimationFrame.bind(globalThis):clearTimeout;
    let pointerX=0,pointerY=0,targetPointerX=0,targetPointerY=0,pointerStrength=0,pointerActive=false;
    let matteMode=0,targetMatteMode=0,animationTime=0,introStart=0,revealProgress=0;
    const mattePalette=[[.11,.20,.38],[.17,.37,.45],[.50,.36,.21],[.31,.43,.34],[.48,.33,.23],[.60,.64,.62]];
    let sourceProgram,sourceLocations,sourceMeshBuffer,sourceIndexBuffer,sourceUint=false,sourceDraws=[],readbackSlots=[],readbackFrame=0,readbackSequence=0;
    let displayProgram,displayLocations,instancing,digitMeshes=[],modelData=[];
    let instanceBatches=Array.from({length:10},()=>new Float32Array(256*14)),instanceCounts=new Uint32Array(10);
    let cellCentersX=new Float64Array(0),cellCentersY=new Float64Array(0),cellRadial=new Float64Array(0),cellSpinSeed=new Uint16Array(0);
    let cellDigit=new Int8Array(0),cellCoverage=new Float32Array(0),cellRed=new Float32Array(0),cellGreen=new Float32Array(0),cellBlue=new Float32Array(0),cellPeak=new Float32Array(0),cellLayer=new Float32Array(0),cellInk=new Float32Array(0);
    const performanceStats=!!options.performanceStats;
    const perf={sourceCpu:0,sourceCpuCount:0,readbackCpu:0,readbackCpuCount:0,classifyCpu:0,classifyCount:0,instancesCpu:0,instancesCount:0,displayCpu:0,displayCount:0,frames:0,sourceUpdates:0,instanceCount:0,sourceGpu:[],displayGpu:[],windowStart:performance.now()};
    const sourceTimer=createGpuTimer(sourceGl,performanceStats),displayTimer=createGpuTimer(displayGl,performanceStats);
    function createGpuTimer(gl,enabled){
      if(!enabled||!gl)return null;
      const ext=gl.getExtension('EXT_disjoint_timer_query_webgl2')||gl.getExtension('EXT_disjoint_timer_query');if(!ext)return null;
      const webgl2=typeof gl.createQuery==='function';let active=null;const pending=[];
      return{begin(){if(active||pending.length>=4)return null;active=webgl2?gl.createQuery():ext.createQueryEXT();if(!active)return null;if(webgl2)gl.beginQuery(ext.TIME_ELAPSED_EXT,active);else ext.beginQueryEXT(ext.TIME_ELAPSED_EXT,active);return active;},end(query){if(!query)return;if(webgl2)gl.endQuery(ext.TIME_ELAPSED_EXT);else ext.endQueryEXT(ext.TIME_ELAPSED_EXT);pending.push(query);active=null;},poll(){if(!pending.length)return null;if(gl.getParameter(ext.GPU_DISJOINT_EXT)){for(const query of pending.splice(0)){if(webgl2)gl.deleteQuery(query);else ext.deleteQueryEXT(query);}return null;}const query=pending[0],available=webgl2?gl.getQueryParameter(query,gl.QUERY_RESULT_AVAILABLE):ext.getQueryObjectEXT(query,ext.QUERY_RESULT_AVAILABLE_EXT);if(!available)return null;const ns=webgl2?gl.getQueryParameter(query,gl.QUERY_RESULT):ext.getQueryObjectEXT(query,ext.QUERY_RESULT_EXT);pending.shift();if(webgl2)gl.deleteQuery(query);else ext.deleteQueryEXT(query);return ns/1e6;}};
    }
    function addPerf(key,value,countKey){if(!performanceStats)return;perf[key]+=value;perf[countKey]++;}
    function setDisplayRate(rate){if(displayRate===rate)return;displayRate=rate;renderInterval=1000/rate;lastDisplayRateChange=performance.now();slowFrameStreak=stableFrameStreak=gpuSlowStreak=gpuStableStreak=0;}
    function shader(gl,type,src){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)){const e=gl.getShaderInfoLog(s);gl.deleteShader(s);throw Error(e||'Shader compilation failed');}return s;}
    function link(gl,vs,fs){const p=gl.createProgram(),v=shader(gl,gl.VERTEX_SHADER,vs),f=shader(gl,gl.FRAGMENT_SHADER,fs);gl.attachShader(p,v);gl.attachShader(p,f);gl.linkProgram(p);gl.deleteShader(v);gl.deleteShader(f);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p)||'Program link failed');return p;}
    function initSource(){
      if(!sourceGl)return false;const gl=sourceGl;
      const vs=sourceWebGL2?`#version 300 es\nin vec3 aPosition;in vec3 aNormal;in vec3 aColor;in float aLayer;uniform mat3 uRotation;uniform float uCamera;uniform float uFocal;uniform vec2 uResolution;uniform float uNear;uniform float uFar;out vec3 vPosition;out vec3 vNormal;out vec3 vColor;out float vLayer;void main(){vec3 p=uRotation*aPosition;float d=uCamera-p.z;float zClip=((uFar+uNear)/(uFar-uNear))*d-(2.0*uFar*uNear)/(uFar-uNear);gl_Position=vec4(p.x*(2.0*uFocal/uResolution.x),p.y*(2.0*uFocal/uResolution.y),zClip,d);vPosition=p;vNormal=normalize(uRotation*aNormal);vColor=aColor;vLayer=aLayer;}`:`attribute vec3 aPosition;attribute vec3 aNormal;attribute vec3 aColor;attribute float aLayer;uniform mat3 uRotation;uniform float uCamera;uniform float uFocal;uniform vec2 uResolution;uniform float uNear;uniform float uFar;varying vec3 vPosition;varying vec3 vNormal;varying vec3 vColor;varying float vLayer;void main(){vec3 p=uRotation*aPosition;float d=uCamera-p.z;float zClip=((uFar+uNear)/(uFar-uNear))*d-(2.0*uFar*uNear)/(uFar-uNear);gl_Position=vec4(p.x*(2.0*uFocal/uResolution.x),p.y*(2.0*uFocal/uResolution.y),zClip,d);vPosition=p;vNormal=normalize(uRotation*aNormal);vColor=aColor;vLayer=aLayer;}`;
      const fs=sourceWebGL2?`#version 300 es\nprecision highp float;uniform float uCamera;uniform vec3 uLight;in vec3 vPosition;in vec3 vNormal;in vec3 vColor;in float vLayer;out vec4 outColor;void main(){vec3 N=normalize(vNormal);vec3 V=normalize(vec3(-vPosition.x,-vPosition.y,uCamera-vPosition.z));vec3 L=normalize(uLight);vec3 H=normalize(L+V);float diffuse=max(dot(N,L),0.0);float ndv=clamp(dot(N,V),0.0,1.0);float spec=pow(max(dot(N,H),0.0),38.0);float broad=pow(max(dot(N,H),0.0),8.0);float rim=pow(1.0-ndv,2.45);float backFill=max(dot(N,normalize(vec3(.55,-.42,-.72))),0.0);vec3 color=vColor*(.20+.72*diffuse+.12*backFill)+vec3(1.0)*(.82*spec+.10*broad)+vColor*(.30*rim);outColor=vec4(pow(clamp(color,0.0,1.0),vec3(.88)),(vLayer*5.0+1.0)/6.0);}`:`precision highp float;uniform float uCamera;uniform vec3 uLight;varying vec3 vPosition;varying vec3 vNormal;varying vec3 vColor;varying float vLayer;void main(){vec3 N=normalize(vNormal);vec3 V=normalize(vec3(-vPosition.x,-vPosition.y,uCamera-vPosition.z));vec3 L=normalize(uLight);vec3 H=normalize(L+V);float diffuse=max(dot(N,L),0.0);float ndv=clamp(dot(N,V),0.0,1.0);float spec=pow(max(dot(N,H),0.0),38.0);float broad=pow(max(dot(N,H),0.0),8.0);float rim=pow(1.0-ndv,2.45);float backFill=max(dot(N,normalize(vec3(.55,-.42,-.72))),0.0);vec3 color=vColor*(.20+.72*diffuse+.12*backFill)+vec3(1.0)*(.82*spec+.10*broad)+vColor*(.30*rim);gl_FragColor=vec4(pow(clamp(color,0.0,1.0),vec3(.88)),(vLayer*5.0+1.0)/6.0);}`;
      try{sourceProgram=link(gl,vs,fs);gl.useProgram(sourceProgram);sourceLocations={position:gl.getAttribLocation(sourceProgram,'aPosition'),normal:gl.getAttribLocation(sourceProgram,'aNormal'),color:gl.getAttribLocation(sourceProgram,'aColor'),layer:gl.getAttribLocation(sourceProgram,'aLayer'),rotation:gl.getUniformLocation(sourceProgram,'uRotation'),camera:gl.getUniformLocation(sourceProgram,'uCamera'),focal:gl.getUniformLocation(sourceProgram,'uFocal'),resolution:gl.getUniformLocation(sourceProgram,'uResolution'),near:gl.getUniformLocation(sourceProgram,'uNear'),far:gl.getUniformLocation(sourceProgram,'uFar'),light:gl.getUniformLocation(sourceProgram,'uLight')};
        sourceMeshBuffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,sourceMeshBuffer);gl.bufferData(gl.ARRAY_BUFFER,mesh,gl.STATIC_DRAW);mesh=null;for(const [loc,sz,off] of [[sourceLocations.position,3,0],[sourceLocations.normal,3,12],[sourceLocations.color,3,24],[sourceLocations.layer,1,36]]){gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,sz,gl.FLOAT,false,strideBytes,off);}
        sourceIndexBuffer=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,sourceIndexBuffer);sourceUint=sourceWebGL2||!!gl.getExtension('OES_element_index_uint');
        if(sourceUint){const all=new Uint32Array(indexCount);let k=0;for(let f=0;f<fiberCount;f++){const base=f*verticesPerFiber;for(let j=0;j<localIndices.length;j++)all[k++]=base+localIndices[j];}gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,all,gl.STATIC_DRAW);}
        else{const fibersPerChunk=Math.floor(65535/verticesPerFiber);sourceDraws=[];for(let start=0;start<fiberCount;start+=fibersPerChunk){const count=Math.min(fibersPerChunk,fiberCount-start),chunk=new Uint16Array(count*indicesPerFiber);let k=0;for(let f=0;f<count;f++){const base=f*verticesPerFiber;for(let j=0;j<localIndices.length;j++)chunk[k++]=base+localIndices[j];}const buffer=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,buffer);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,chunk,gl.STATIC_DRAW);sourceDraws.push({start,count,buffer});}}
        gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);gl.disable(gl.BLEND);gl.disable(gl.CULL_FACE);gl.pixelStorei(gl.PACK_ALIGNMENT,1);gl.uniform1f(sourceLocations.camera,camera);gl.uniform3f(sourceLocations.light,...light);
        if(sourceWebGL2)readbackSlots=Array.from({length:2},()=>{const buffer=gl.createBuffer();gl.bindBuffer(gl.PIXEL_PACK_BUFFER,buffer);gl.bufferData(gl.PIXEL_PACK_BUFFER,sourceW*sourceH*4,gl.STREAM_READ);return{buffer,sync:null,frame:0};});
        return true;
      }catch(e){console.error('Source WebGL initialization failed:',e);return false;}
    }
    function initDisplay(){
      if(!displayGl)return false;const gl=displayGl;instancing=gl.getExtension('ANGLE_instanced_arrays');if(!instancing){console.error('ANGLE_instanced_arrays is unavailable');return false;}
      const vs=`attribute vec3 aPosition;attribute vec3 aNormal;attribute vec4 aBasis;attribute vec4 aMotion;attribute vec2 aOffset;attribute vec4 aTint;uniform vec2 uResolution;uniform vec3 uLight;uniform vec4 uPose;varying vec3 vNormal;varying vec3 vPosition;varying vec3 vColor;varying float vAlpha;varying float vBloom;void main(){float cs=aMotion.z,sn=aMotion.w;mat4 M=mat4(vec4(aBasis.x*cs-aBasis.z*sn,0.0,aBasis.y*cs-aBasis.w*sn,0.0),vec4(uPose.x*aMotion.x,uPose.y*aMotion.x,uPose.z*aMotion.x,0.0),vec4(aBasis.x*sn+aBasis.z*cs,-uPose.w*aMotion.y,aBasis.y*sn+aBasis.w*cs,0.0),vec4(aOffset,0.0,1.0));vec3 p=(M*vec4(aPosition,1.0)).xyz;vec3 n=normalize(mat3(M)*aNormal);gl_Position=vec4(p.x*2.0/uResolution.x,p.y*2.0/uResolution.y,clamp(-p.z/120.0,-.95,.95),1.0);vPosition=p;vNormal=n;vColor=aTint.rgb;vAlpha=aTint.a;vBloom=aTint.a;}`;
      const fs=`precision highp float;uniform vec3 uLight;uniform float uMatteMode;varying vec3 vNormal;varying vec3 vPosition;varying vec3 vColor;varying float vAlpha;varying float vBloom;void main(){vec3 N=normalize(vNormal),V=normalize(vec3(0.0,0.0,1.0)),L=normalize(uLight),H=normalize(L+V);float diff=max(dot(N,L),0.0);float ndv=clamp(dot(N,V),0.0,1.0);float spec=pow(max(dot(N,H),0.0),32.0);float broad=pow(max(dot(N,H),0.0),7.0);float rim=pow(1.0-ndv,2.0);float sheen=mix(1.0,.16,uMatteMode);vec3 side=vColor*(.18+.58*diff)+vColor*.20*rim;vec3 face=vColor*(.34+.72*diff)+vec3(1.0)*(.78*spec+.12*broad)*sheen+vColor*.20*rim;vec3 color=mix(side,face,step(.52,abs(N.z)));color=mix(color,vec3(1.0),vBloom*.22*sheen);gl_FragColor=vec4(pow(clamp(color,0.0,1.0),vec3(.90)),vAlpha);}`;
      try{displayProgram=link(gl,vs,fs);gl.useProgram(displayProgram);displayLocations={position:gl.getAttribLocation(displayProgram,'aPosition'),normal:gl.getAttribLocation(displayProgram,'aNormal'),basis:gl.getAttribLocation(displayProgram,'aBasis'),motion:gl.getAttribLocation(displayProgram,'aMotion'),offset:gl.getAttribLocation(displayProgram,'aOffset'),tint:gl.getAttribLocation(displayProgram,'aTint'),resolution:gl.getUniformLocation(displayProgram,'uResolution'),light:gl.getUniformLocation(displayProgram,'uLight'),pose:gl.getUniformLocation(displayProgram,'uPose'),matteMode:gl.getUniformLocation(displayProgram,'uMatteMode')};
        const sources=digitSources;if(!sources||sources.length!==10)throw Error('The ten source Blender digit meshes are missing.');
        const bytes=s=>{const b=atob(s),a=new Uint8Array(b.length);for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);return a;};
        modelData=sources.map(s=>{const vertices=new Float32Array(bytes(s.v).buffer);let minZ=Infinity,maxZ=-Infinity;for(let i=2;i<vertices.length;i+=6){minZ=Math.min(minZ,vertices[i]);maxZ=Math.max(maxZ,vertices[i]);}return{width:s.width,depth:maxZ-minZ,vertices,indices:new Uint16Array(bytes(s.i).buffer),indexCount:s.ic};});
        digitMeshes=modelData.map(m=>{const vb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,vb);gl.bufferData(gl.ARRAY_BUFFER,m.vertices,gl.STATIC_DRAW);const ib=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,m.indices,gl.STATIC_DRAW);return{vb,ib,count:m.indexCount,instances:gl.createBuffer(),instanceCount:0,instanceCapacityBytes:0};});
        gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.disable(gl.CULL_FACE);return true;
      }catch(e){console.error('Digit renderer initialization failed:',e);return false;}
    }
    const sourceReady=initSource(),displayReady=initDisplay();
    if(!sourceReady||!displayReady)throw new Error('Hopf WebGL renderer could not initialize.');
    const rotationMatrix=new Float32Array(9);
    function rebuildCellCache(){
      const count=cols*rows;
      cellCentersX=new Float64Array(cols);cellCentersY=new Float64Array(rows);
      cellRadial=new Float64Array(count);cellSpinSeed=new Uint16Array(count);
      cellDigit=new Int8Array(count);cellDigit.fill(-1);cellCoverage=new Float32Array(count);cellRed=new Float32Array(count);cellGreen=new Float32Array(count);cellBlue=new Float32Array(count);cellPeak=new Float32Array(count);cellLayer=new Float32Array(count);cellInk=new Float32Array(count);
      const halfDiagonal=Math.hypot(W*.5,H*.5)||1;
      for(let gx=0;gx<cols;gx++)cellCentersX[gx]=gx*cellW+cellW*.5;
      for(let gy=0;gy<rows;gy++)cellCentersY[gy]=gy*cellH+cellH*.5;
      for(let gy=0;gy<rows;gy++)for(let gx=0;gx<cols;gx++){
        const index=gy*cols+gx,cellX=cellCentersX[gx],cellY=cellCentersY[gy];
        cellRadial[index]=Math.hypot((cellX-W*.5)/halfDiagonal,(cellY-H*.5)/halfDiagonal);
        cellSpinSeed[index]=(gx*37+gy*91)%997;
      }
    }
    function makeRotation(){const ca=Math.cos(angleX),sa=Math.sin(angleX),cb=Math.cos(angleY),sb=Math.sin(angleY),cc=Math.cos(angleZ),sc=Math.sin(angleZ);rotationMatrix[0]=cc*cb;rotationMatrix[1]=sc*cb;rotationMatrix[2]=-sb;rotationMatrix[3]=cc*sb*sa-sc*ca;rotationMatrix[4]=sc*sb*sa+cc*ca;rotationMatrix[5]=cb*sa;rotationMatrix[6]=cc*sb*ca+sc*sa;rotationMatrix[7]=sc*sb*ca-cc*sa;rotationMatrix[8]=cb*ca;return rotationMatrix;}
    function renderSource(){const gl=sourceGl,timer=sourceTimer&&sourceTimer.begin(),R=makeRotation(),focal=Math.min(W,H)*.43*(camera-maxRadius)/maxRadius,near=Math.max(.001,camera-maxRadius-.25),far=camera+maxRadius+.25;gl.viewport(0,0,sourceW,sourceH);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.useProgram(sourceProgram);gl.uniformMatrix3fv(sourceLocations.rotation,false,R);gl.uniform1f(sourceLocations.focal,focal);gl.uniform2f(sourceLocations.resolution,W,H);gl.uniform1f(sourceLocations.near,near);gl.uniform1f(sourceLocations.far,far);gl.bindBuffer(gl.ARRAY_BUFFER,sourceMeshBuffer);if(sourceUint){gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,sourceIndexBuffer);gl.vertexAttribPointer(sourceLocations.position,3,gl.FLOAT,false,strideBytes,0);gl.vertexAttribPointer(sourceLocations.normal,3,gl.FLOAT,false,strideBytes,12);gl.vertexAttribPointer(sourceLocations.color,3,gl.FLOAT,false,strideBytes,24);gl.vertexAttribPointer(sourceLocations.layer,1,gl.FLOAT,false,strideBytes,36);gl.drawElements(gl.TRIANGLES,indexCount,gl.UNSIGNED_INT,0);}else for(const draw of sourceDraws){const off=draw.start*verticesPerFiber*strideBytes;gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,draw.buffer);gl.vertexAttribPointer(sourceLocations.position,3,gl.FLOAT,false,strideBytes,off);gl.vertexAttribPointer(sourceLocations.normal,3,gl.FLOAT,false,strideBytes,off+12);gl.vertexAttribPointer(sourceLocations.color,3,gl.FLOAT,false,strideBytes,off+24);gl.vertexAttribPointer(sourceLocations.layer,1,gl.FLOAT,false,strideBytes,off+36);gl.drawElements(gl.TRIANGLES,draw.count*indicesPerFiber,gl.UNSIGNED_SHORT,0);}if(sourceTimer){sourceTimer.end(timer);const gpu=sourceTimer.poll();if(gpu!==null){perf.sourceGpu.push(gpu);if(perf.sourceGpu.length>20)perf.sourceGpu.shift();}}}
    function collectSourcePixels(queueNewReadback){
      if(!sourceWebGL2)return false;
      const start=performance.now(),gl=sourceGl;let newest=null;
      for(const slot of readbackSlots){if(!slot.sync)continue;const status=gl.clientWaitSync(slot.sync,0,0);if(status===gl.ALREADY_SIGNALED||status===gl.CONDITION_SATISFIED){if(!newest||slot.frame>newest.frame)newest=slot;}else if(status===gl.WAIT_FAILED){gl.deleteSync(slot.sync);slot.sync=null;}}
      let updated=false;
      if(newest){gl.bindBuffer(gl.PIXEL_PACK_BUFFER,newest.buffer);gl.getBufferSubData(gl.PIXEL_PACK_BUFFER,0,pixels);gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);readbackFrame=newest.frame;for(const slot of readbackSlots){if(slot.sync&&slot.frame<=readbackFrame){gl.deleteSync(slot.sync);slot.sync=null;}}updated=true;}
      if(queueNewReadback){let queued=false;for(const slot of readbackSlots){if(slot.sync)continue;gl.bindBuffer(gl.PIXEL_PACK_BUFFER,slot.buffer);gl.readPixels(0,0,sourceW,sourceH,gl.RGBA,gl.UNSIGNED_BYTE,0);slot.sync=gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE,0);slot.frame=++readbackSequence;gl.flush();gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);if(!slot.sync){gl.readPixels(0,0,sourceW,sourceH,gl.RGBA,gl.UNSIGNED_BYTE,pixels);updated=true;}queued=true;break;}if(!queued){sourceBacklogCount++;if(sourceBacklogCount>=2){sourceRate=Math.max(sourceRateMin,sourceRate-2);sourceBacklogCount=0;lastSourceRecovery=performance.now();}}else if(sourceRate<sourceRateMax&&performance.now()-lastSourceRecovery>6000){sourceRate=Math.min(sourceRateMax,sourceRate+1);lastSourceRecovery=performance.now();}}
      addPerf('readbackCpu',performance.now()-start,'readbackCpuCount');return updated;
    }
    function classifyPixels(){
      const start=performance.now();let active=0;
      for(let gy=0;gy<rows;gy++)for(let gx=0;gx<cols;gx++){
        const index=gy*cols+gx;let r=0,g=0,b=0,covered=0,peak=0,layerSum=0;
        for(let sy=0;sy<sampleY;sy++){const py=sourceH-1-(gy*sampleY+sy),rowOffset=py*sourceW*4;for(let sx=0;sx<sampleX;sx++){const o=rowOffset+(gx*sampleX+sx)*4;if(pixels[o+3]>12){const pr=pixels[o],pg=pixels[o+1],pb=pixels[o+2];r+=pr;g+=pg;b+=pb;covered++;layerSum+=((pixels[o+3]/255*bandCount)-1)/(bandCount-1);peak=Math.max(peak,(.2126*pr+.7152*pg+.0722*pb)/255);}}}
        if(!covered){cellDigit[index]=-1;continue;}
        const coverage=covered/(sampleX*sampleY);r=Math.round(r/covered);g=Math.round(g/covered);b=Math.round(b/covered);const lum=(.2126*r+.7152*g+.0722*b)/255,intensity=clamp(lum*(.32+.68*coverage),0,1),rampIndex=clamp(Math.round(1+intensity*(glyphRamp.length-2)),1,glyphRamp.length-1);
        if(glyphRamp[rampIndex]===' '){cellDigit[index]=-1;continue;}
        cellDigit[index]=rampToDigit[rampIndex];cellCoverage[index]=coverage;cellRed[index]=r/255;cellGreen[index]=g/255;cellBlue[index]=b/255;cellPeak[index]=peak;cellLayer[index]=layerSum/covered;cellInk[index]=(rampIndex-1)/(glyphRamp.length-2);active++;
      }
      perf.instanceCount=active;addPerf('classifyCpu',performance.now()-start,'classifyCount');
    }
    function reserveInstanceBuffer(digit,required){let batch=instanceBatches[digit];if(required*14>batch.length){const capacity=Math.max(required,Math.ceil(batch.length/14*1.5));const grown=new Float32Array(capacity*14);grown.set(batch);instanceBatches[digit]=batch=grown;}return batch;}
    function buildInstances(){
      const start=performance.now();instanceCounts.fill(0);const pulseScale=1+.035*matteMode*Math.sin(animationTime*2.7);
      for(let gy=0;gy<rows;gy++)for(let gx=0;gx<cols;gx++){
        const cellIndex=gy*cols+gx,digit=cellDigit[cellIndex];if(digit<0)continue;
        const coverage=cellCoverage[cellIndex],peak=cellPeak[cellIndex],r=cellRed[cellIndex],g=cellGreen[cellIndex],b=cellBlue[cellIndex],ink=cellInk[cellIndex],layer=cellLayer[cellIndex];
        const cellX=cellCentersX[gx],cellY=cellCentersY[gy],radial=cellRadial[cellIndex];
        const revealEdge=revealProgress*1.08-radial;if(revealEdge<0)continue;
        const revealAlpha=clamp(revealEdge/.09,0,1);
        const m=modelData[digit],h=fontSize*dpr*glyphScale,w=cellW*dpr*glyphScale;
        let x=cellX*dpr-canvas.width*.5,y=canvas.height*.5-cellY*dpr;
        if(pointerStrength>.002){
          let dx=cellX-pointerX,dy=cellY-pointerY,dist=Math.hypot(dx,dy),ux,uy;
          if(dist<.01){const a=((gx*73856093)^(gy*19349663))%6283/1000;ux=Math.cos(a);uy=Math.sin(a);}else{ux=dx/dist;uy=dy/dist;}
          const q=clamp(1-dist/112,0,1),falloff=q*q*(3-2*q),push=46*falloff*pointerStrength,swirl=13*falloff*pointerStrength;
          x+=(ux*push-uy*swirl)*dpr;y-=(uy*push+ux*swirl)*dpr;
        }
        x*=pulseScale;y*=pulseScale;
        const alpha=(.38+coverage*.62)*revealAlpha;
        let tintR=r,tintG=g,tintB=b;
        if(matteMode>.001){
          const count=mattePalette.length,layerIndex=clamp(layer*(count-1),0,count-1),shimmer=.14*Math.sin(animationTime*.72+gx*.014+gy*.018),phase=clamp(layerIndex+shimmer,0,count-1),index=Math.min(count-2,Math.floor(phase)),blend=phase>=count-1?1:phase-index,ease=blend*blend*(3-2*blend),c0=mattePalette[index],c1=mattePalette[index+1],glow=.94+.06*Math.sin(animationTime*1.15+gx*.01+gy*.013);
          tintR+=( (c0[0]+(c1[0]-c0[0])*ease)*glow-tintR)*matteMode;tintG+=( (c0[1]+(c1[1]-c0[1])*ease)*glow-tintG)*matteMode;tintB+=( (c0[2]+(c1[2]-c0[2])*ease)*glow-tintB)*matteMode;
        }
        const inkScale=.36+.64*ink,sy=h*.90*inkScale*pulseScale,sz=h*1.30*inkScale*pulseScale,sx=Math.max(.08,(w*.92*inkScale-m.depth*sz*poseSb)/(m.width*poseCb))*pulseScale;
        // Give each instance its own phase and slightly different angular speed. Rotate
        // around the glyph's local vertical axis so the real extrusion turns edge-on and
        // back while each character remains anchored to its original screen-space cell.
        const spinSeed=cellSpinSeed[cellIndex],spinPhase=spinSeed/997*Math.PI*2;
        const spin=animationTime*(7.2+(spinSeed%17)*.055)+spinPhase,cs=Math.cos(spin),sn=Math.sin(spin);
        const x0=poseCb*sx,z0=-poseSb*sx;
        const x2=poseSb*poseCa*sz,z2=poseCb*poseCa*sz;
        const instanceIndex=instanceCounts[digit]++,batch=reserveInstanceBuffer(digit,instanceIndex+1),o=instanceIndex*14;
        batch[o]=x0;batch[o+1]=z0;batch[o+2]=x2;batch[o+3]=z2;
        batch[o+4]=sy;batch[o+5]=sz;batch[o+6]=cs;batch[o+7]=sn;
        batch[o+8]=x;batch[o+9]=y;batch[o+10]=tintR;batch[o+11]=tintG;batch[o+12]=tintB;batch[o+13]=alpha;
      }
      addPerf('instancesCpu',performance.now()-start,'instancesCount');
      return instanceCounts;
    }
    function renderDigits(counts){
      const start=performance.now(),gl=displayGl,timer=displayTimer&&displayTimer.begin();
      gl.viewport(0,0,canvas.width,canvas.height);gl.clearColor(0,0,0,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.useProgram(displayProgram);gl.uniform2f(displayLocations.resolution,canvas.width,canvas.height);gl.uniform3f(displayLocations.light,-.38,.68,.94);gl.uniform4f(displayLocations.pose,poseSb*poseSa,poseCa,poseCb*poseSa,poseSa);gl.uniform1f(displayLocations.matteMode,matteMode);
      for(let d=0;d<digitMeshes.length;d++){
        const batch=instanceBatches[d],item=digitMeshes[d];item.instanceCount=counts[d];if(!item.instanceCount)continue;
        gl.bindBuffer(gl.ARRAY_BUFFER,item.vb);gl.vertexAttribPointer(displayLocations.position,3,gl.FLOAT,false,24,0);gl.enableVertexAttribArray(displayLocations.position);gl.vertexAttribPointer(displayLocations.normal,3,gl.FLOAT,false,24,12);gl.enableVertexAttribArray(displayLocations.normal);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,item.ib);gl.bindBuffer(gl.ARRAY_BUFFER,item.instances);
        if(item.instanceCapacityBytes<batch.byteLength){gl.bufferData(gl.ARRAY_BUFFER,batch.byteLength,gl.DYNAMIC_DRAW);item.instanceCapacityBytes=batch.byteLength;}
        gl.bufferSubData(gl.ARRAY_BUFFER,0,batch.subarray(0,item.instanceCount*14));const stride=14*4,attrs=[[displayLocations.basis,4,0],[displayLocations.motion,4,16],[displayLocations.offset,2,32],[displayLocations.tint,4,40]];
        for(const [loc,size,off] of attrs){gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,size,gl.FLOAT,false,stride,off);instancing.vertexAttribDivisorANGLE(loc,1);}
        instancing.drawElementsInstancedANGLE(gl.TRIANGLES,item.count,gl.UNSIGNED_SHORT,0,item.instanceCount);
        for(const [loc] of attrs)instancing.vertexAttribDivisorANGLE(loc,0);
      }
      if(displayTimer){displayTimer.end(timer);const gpu=displayTimer.poll();if(gpu!==null){perf.displayGpu.push(gpu);if(perf.displayGpu.length>20)perf.displayGpu.shift();if(gpu>12){gpuSlowStreak++;gpuStableStreak=0;}else{gpuStableStreak++;gpuSlowStreak=Math.max(0,gpuSlowStreak-1);}if(displayRate===60&&gpuSlowStreak>=8)setDisplayRate(30);else if(displayRate===30&&gpuStableStreak>=450&&performance.now()-lastDisplayRateChange>10000)setDisplayRate(60);}}
      addPerf('displayCpu',performance.now()-start,'displayCount');
    }
    function render(){
      if(!sourceW||!sourceH)return;
      const now=performance.now(),sourceDue=!lastSourceRender||now-lastSourceRender>=1000/sourceRate;let updated=false;
      if(sourceDue){const start=performance.now();renderSource();addPerf('sourceCpu',performance.now()-start,'sourceCpuCount');lastSourceRender=now;perf.sourceUpdates++;
        if(sourceWebGL2)updated=collectSourcePixels(true);
        else{const readStart=performance.now();sourceGl.readPixels(0,0,sourceW,sourceH,sourceGl.RGBA,sourceGl.UNSIGNED_BYTE,pixels);addPerf('readbackCpu',performance.now()-readStart,'readbackCpuCount');updated=true;}
      }else if(sourceWebGL2)updated=collectSourcePixels(false);
      if(updated)classifyPixels();
      renderDigits(buildInstances());perf.frames++;
    }
    function renderMeasured(){render();lastRender=performance.now();}
    function resize(width,height,pixelRatio){const nextW=Math.max(1,width),nextH=Math.max(1,height),nextDpr=Math.min(Math.max(pixelRatio||1,2),2);if(nextW===W&&nextH===H&&nextDpr===dpr)return;const dimensionsChanged=nextW!==W||nextH!==H;W=nextW;H=nextH;dpr=nextDpr;const pw=Math.round(W*dpr),ph=Math.round(H*dpr);fontSize=clamp(Math.round(Math.min(W,H)/96),7,10);cellW=fontSize*.62*cellSpacingScale;cellH=fontSize*1.04*cellSpacingScale;const nextCols=Math.max(1,Math.floor(W/cellW)),nextRows=Math.max(1,Math.floor(H/cellH)),gridChanged=nextCols!==cols||nextRows!==rows;cols=nextCols;rows=nextRows;if(canvas.width!==pw)canvas.width=pw;if(canvas.height!==ph)canvas.height=ph;sourceW=cols*sampleX;sourceH=rows*sampleY;if(sourceCanvas.width!==sourceW)sourceCanvas.width=sourceW;if(sourceCanvas.height!==sourceH)sourceCanvas.height=sourceH;if(pixels.length!==sourceW*sourceH*4)pixels=new Uint8Array(sourceW*sourceH*4);if(sourceWebGL2){const gl=sourceGl;for(const slot of readbackSlots){if(slot.sync){gl.deleteSync(slot.sync);slot.sync=null;}gl.bindBuffer(gl.PIXEL_PACK_BUFFER,slot.buffer);gl.bufferData(gl.PIXEL_PACK_BUFFER,sourceW*sourceH*4,gl.STREAM_READ);}gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);readbackFrame=readbackSequence=0;sourceBacklogCount=0;}if(dimensionsChanged||gridChanged||cellRadial.length!==cols*rows)rebuildCellCache();lastSourceRender=0;renderMeasured();}
    function setPointer(x,y,active){targetPointerX=x;targetPointerY=y;pointerActive=!!active;}
    function toggleMatteMode(){targetMatteMode=targetMatteMode>.5?0:1;return targetMatteMode>.5;}
    // Keep the full-detail 3D scene, but leave the GPU idle when a frame is expensive.
    function scheduleFrame(delay=0){if(!visible||rafId||renderTimer)return;if(delay>0){renderTimer=setTimeout(()=>{renderTimer=0;if(visible)rafId=requestFrame(animate);},delay);}else rafId=requestFrame(animate);}
    function setVisible(next){visible=!!next;if(!visible){if(rafId)cancelFrame(rafId);if(renderTimer)clearTimeout(renderTimer);rafId=0;renderTimer=0;lastTime=0;lastSourceRender=0;return;}scheduleFrame();}
    function animate(time){rafId=0;if(!visible)return;if(!lastTime)lastTime=time;if(!introStart)introStart=time||1;const dt=Math.max(0,(time-lastTime)/1000);lastTime=time;frameDtAverage=frameDtAverage*.9+dt*.1;if(dt>.025){slowFrameStreak++;stableFrameStreak=0;}else{stableFrameStreak++;slowFrameStreak=Math.max(0,slowFrameStreak-1);}if(displayRate===60&&(slowFrameStreak>=12||frameDtAverage>.022)&&time-lastDisplayRateChange>1000)setDisplayRate(30);else if(displayRate===30&&stableFrameStreak>=600&&frameDtAverage<.019&&time-lastDisplayRateChange>10000)setDisplayRate(60);animationTime=time*.001;const intro=clamp((time-introStart)/3200,0,1);revealProgress=intro*intro*(3-2*intro);const pointerEase=1-Math.exp(-dt*12);pointerX+=(targetPointerX-pointerX)*pointerEase;pointerY+=(targetPointerY-pointerY)*pointerEase;pointerStrength+=((pointerActive?1:0)-pointerStrength)*(1-Math.exp(-dt*7));matteMode+=(targetMatteMode-matteMode)*(1-Math.exp(-dt*3));angleX+=dt*.19;angleY+=dt*.29;angleZ+=dt*.105;if(time-lastRender>=renderInterval)renderMeasured();const wait=Math.max(0,animationInterval-(performance.now()-time)-1);scheduleFrame(wait);}
    function start(){perf.windowStart=performance.now();perf.frames=perf.sourceUpdates=0;perf.sourceCpu=perf.readbackCpu=perf.classifyCpu=perf.instancesCpu=perf.displayCpu=0;perf.sourceCpuCount=perf.readbackCpuCount=perf.classifyCount=perf.instancesCount=perf.displayCount=0;perf.sourceGpu.length=perf.displayGpu.length=0;scheduleFrame();}
    function getStats(){const now=performance.now(),elapsed=Math.max(1,now-perf.windowStart),mean=(sum,count)=>count?sum/count:0,meanList=list=>list.length?list.reduce((a,b)=>a+b,0)/list.length:0;const stats={framesPerSecond:Math.round(perf.frames*1000/elapsed),displayRate,sourceUpdatesPerSecond:Number((perf.sourceUpdates*1000/elapsed).toFixed(1)),sourceRate:Number(sourceRate.toFixed(1)),sourceQuality,sourceTriangles:indexCount/3,sourceResolution:[sourceW,sourceH],grid:[cols,rows],classifiedCells:perf.instanceCount,readbackBacklog:readbackSlots.filter(slot=>slot.sync).length,webgl2:sourceWebGL2,gpuTimers:!!(sourceTimer&&displayTimer),cpuMs:{source:Number(mean(perf.sourceCpu,perf.sourceCpuCount).toFixed(2)),readback:Number(mean(perf.readbackCpu,perf.readbackCpuCount).toFixed(2)),classification:Number(mean(perf.classifyCpu,perf.classifyCount).toFixed(2)),instanceBuild:Number(mean(perf.instancesCpu,perf.instancesCount).toFixed(2)),displaySubmit:Number(mean(perf.displayCpu,perf.displayCount).toFixed(2))},gpuMs:{source:Number(meanList(perf.sourceGpu).toFixed(2)),display:Number(meanList(perf.displayGpu).toFixed(2))}};perf.sourceCpu=perf.readbackCpu=perf.classifyCpu=perf.instancesCpu=perf.displayCpu=0;perf.sourceCpuCount=perf.readbackCpuCount=perf.classifyCount=perf.instancesCount=perf.displayCount=perf.frames=perf.sourceUpdates=0;perf.sourceGpu.length=perf.displayGpu.length=0;perf.windowStart=now;return stats;}
    return {resize,setPointer,toggleMatteMode,setVisible,start,getStats,ready:sourceReady&&displayReady};
  };
