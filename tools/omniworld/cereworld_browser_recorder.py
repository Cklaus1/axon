#!/usr/bin/env python3
"""CereWorld Local Browser Flight Recorder — zero-dependency local session telemetry & diagnostics."""
from __future__ import annotations

import argparse
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

UNSAFE_TELEMETRY_TOKENS = ('cere-t4', 'cuda:1', ':18307', ':18308', 'prod-t4')
FROZEN_BASELINE_FILES = frozenset({
    'trainbench_baseline.json',
    'trainbench_track_b_baseline.json',
    'axon_tools_perf_baseline.json',
})
ERROR_KINDS = frozenset({
    'js_error', 'promise_rejection', 'console_error', 'fetch_error', 'media_error',
})
MAX_EVENTS_PER_BATCH = 100
MAX_STRING_LEN = 1000
REDACT_KEYS = frozenset({'audio_b64', 'image_b64', 'clip_b64', 'password', 'authorization', 'cookie', 'token'})

FLIGHT_RECORDER_JS = (
    '<!-- cere-flight-recorder -->\n<script>(function(){'
    'var sid=crypto.randomUUID?crypto.randomUUID():Math.random().toString(36).slice(2);'
    'var q=[];function log(k,d){q.push({kind:k,ts:Date.now(),session_id:sid,data:d||{}});if(q.length>=50||k.indexOf("error")>=0||k==="dom_snapshot")flush()}'
    'function flush(){if(!q.length)return;var batch=q;q=[];var b=JSON.stringify({session_id:sid,events:batch});'
    "try{fetch('/v1/debug/session/event',{method:'POST',headers:{'Content-Type':'application/json'},body:b,keepalive:true})}catch(e){}}"
    'log("page_load",{url:location.href,protocol:location.protocol,isSecureContext:!!window.isSecureContext,'
    'hasMediaDevices:!!(navigator.mediaDevices&&navigator.mediaDevices.getUserMedia),vw:innerWidth,vh:innerHeight,ua:navigator.userAgent.slice(0,160)});'
    "window.addEventListener('error',function(e){log('js_error',{msg:e.message,src:e.filename,line:e.lineno})});"
    "window.addEventListener('unhandledrejection',function(e){log('promise_rejection',{r:String(e.reason)})});"
    'var ce=console.error;console.error=function(){log("console_error",{m:String(arguments[0])});ce.apply(console,arguments)};'
    'document.addEventListener("click",function(e){var t=e.target;if(t)log("click",{tag:t.tagName,id:t.id||"",txt:(t.textContent||"").trim().slice(0,80)})});'
    'document.addEventListener("change",function(e){var t=e.target;if(t){var v=t.type==="password"?"[redacted]":String(t.value||"").slice(0,80);log("change",{tag:t.tagName,id:t.id||"",val:v})}});'
    'var of=window.fetch;window.fetch=function(u,o){if(String(u).indexOf("/v1/debug/session/")>=0)return of.apply(this,arguments);'
    'var t0=performance.now();return of.apply(this,arguments).then(function(r){'
    'log(r.ok?"fetch":"fetch_error",{url:String(u).slice(0,200),method:(o&&o.method)||"GET",status:r.status,ok:r.ok,ms:Math.round(performance.now()-t0)});return r},'
    'function(e){log("fetch_error",{url:String(u).slice(0,200),err:String(e),ok:false});throw e})};'
    'document.addEventListener("error",function(e){var t=e.target;if(t&&(t.tagName==="VIDEO"||t.tagName==="AUDIO"))log("media_error",{tag:t.tagName,src:t.currentSrc||t.src||""})},true);'
    'document.addEventListener("stalled",function(e){var t=e.target;if(t&&(t.tagName==="VIDEO"||t.tagName==="AUDIO"))log("media_stall",{tag:t.tagName})},true);'
    'var curMouse={x:0,y:0,norm_x:0,norm_y:0},curHover={tag:"",id:"",cls:"",txt:"",rect:null},trail=[],lastM=0;'
    'var chEl=null;function drawCross(el,cx,cy){if(!chEl){chEl=document.createElement("div");chEl.id="cereCross";'
    'chEl.style.cssText="position:fixed;z-index:99998;pointer-events:none;border:2px solid #22d3ee;border-radius:4px;box-shadow:0 0 8px rgba(34,211,238,0.6);display:none";document.body&&document.body.appendChild(chEl)}'
    'if(cx<0||cy<0){chEl.style.display="none";return}'
    'if(el&&el.getBoundingClientRect&&el.id!=="cereVoiceFbBtn"&&el.id!=="cereFbRecBanner"&&!(el.closest&&(el.closest("#cereFbPanel")||el.closest(".win-voice-btn")))){var r=el.getBoundingClientRect();chEl.style.display="block";chEl.style.left=r.left+"px";chEl.style.top=r.top+"px";chEl.style.width=Math.max(12,r.width)+"px";chEl.style.height=Math.max(12,r.height)+"px"}'
    'else{chEl.style.display="block";chEl.style.left=(cx-6)+"px";chEl.style.top=(cy-6)+"px";chEl.style.width="12px";chEl.style.height="12px"}}'
    "document.addEventListener('mousemove',function(e){var now=Date.now();if(now-lastM<100)return;lastM=now;"
    'curMouse={x:e.clientX,y:e.clientY,norm_x:innerWidth?+(e.clientX/innerWidth).toFixed(4):0,norm_y:innerHeight?+(e.clientY/innerHeight).toFixed(4):0};'
    'var el=document.elementFromPoint(e.clientX,e.clientY);'
    'var isOwn=el&&(el.id==="cereVoiceFbBtn"||el.id==="cereFbToast"||el.id==="cereCross"||el.id==="cereFbRecBanner"||(el.closest&&(el.closest("#cereFbPanel")||el.closest(".win-voice-btn"))));'
    'var br=(el&&!isOwn&&el.getBoundingClientRect)?el.getBoundingClientRect():null;'
    'if(el&&!isOwn){curHover={tag:el.tagName,id:el.id||"",cls:(el.className||"").toString().slice(0,60),txt:(el.textContent||"").trim().slice(0,80),rect:br?{x:Math.round(br.left),y:Math.round(br.top),w:Math.round(br.width),h:Math.round(br.height)}:null};lastTargetHover=curHover;lastTargetMouse=curMouse}'
    'if(vfActive){trail.push({x:e.clientX,y:e.clientY,t:now,el:curHover.id||curHover.tag});if(trail.length>40)trail.shift();if(!isOwn)drawCross(el,e.clientX,e.clientY)}},{passive:true});'
    'var vb=document.createElement("button");vb.id="cereVoiceFbBtn";vb.textContent="\\uD83C\\uDFA4 Feedback";vb.title="Click (or Alt+V) to record UI/Bug feedback while pointing your mouse";'
    'vb.style.cssText="position:fixed;bottom:8px;right:8px;z-index:99999;background:rgba(10,22,38,0.92);color:#22d3ee;border:1px solid #22d3ee;border-radius:8px;padding:5px 10px;font-size:11px;font-weight:600;cursor:pointer;opacity:0.92;box-shadow:0 4px 16px rgba(0,0,0,0.45);";'
    'var panel=document.createElement("div");panel.id="cereFbPanel";'
    'panel.style.cssText="position:fixed;bottom:66px;right:10px;z-index:100000;width:min(320px,calc(100vw - 20px));background:rgba(15,20,34,0.97);color:#f1f5f9;border:1px solid rgba(34,211,238,0.55);border-radius:12px;padding:11px;font-family:system-ui,sans-serif;font-size:12px;display:none;flex-direction:column;gap:8px;box-shadow:0 16px 44px rgba(0,0,0,0.68);backdrop-filter:blur(16px);";'
    'var snapPref=true;try{var spv=localStorage.getItem("cere_fb_include_snap");if(spv==="0")snapPref=false}catch(e){}'
    'panel.innerHTML=\'<div style="display:flex;justify-content:space-between;align-items:center;"><strong id="cereFbTitle" style="color:#22d3ee;font-size:12px;">\\uD83C\\uDFA4 Feedback</strong><button id="cereFbClose" type="button" style="background:transparent;border:none;color:#94a3b8;font-size:15px;cursor:pointer;padding:0 4px;">&times;</button></div>\'+'
    '\'<div id="cereFbStatus" style="font-size:11.5px;color:#94a3b8;display:none;"></div>\'+'
    '\'<input id="cereFbText" type="text" placeholder="Type feedback (point mouse first)..." style="width:100%;box-sizing:border-box;background:#070c18;color:#fff;border:1px solid rgba(148,163,184,0.3);border-radius:7px;padding:6px 8px;font-size:12px;" />\'+'
    '\'<label style="display:flex;align-items:center;gap:6px;font-size:11.5px;color:#cbd5e1;cursor:pointer;user-select:none;"><input id="cereFbSnapChk" type="checkbox" \'+(snapPref?"checked":"")+\' /> Include Snapshot (DOM + hovered UI + screen)</label>\'+'
    '\'<div style="display:flex;gap:6px;align-items:center;justify-content:flex-end;">\'+'
    '\'<button id="cereFbSnapOnly" type="button" style="background:rgba(148,163,184,0.14);color:#e2e8f0;border:1px solid rgba(148,163,184,0.35);border-radius:6px;padding:4px 8px;font-size:11px;cursor:pointer;">Snap Only</button>\'+'
    '\'<button id="cereFbCancelBtn" type="button" style="background:transparent;color:#94a3b8;border:1px solid rgba(148,163,184,0.3);border-radius:6px;padding:4px 8px;font-size:11px;cursor:pointer;">Cancel</button>\'+'
    '\'<button id="cereFbSendBtn" type="button" style="background:#0284c7;color:#fff;border:none;border-radius:6px;padding:4px 11px;font-size:11px;font-weight:600;cursor:pointer;">Send Feedback</button>\'+'
    '\'</div>\';'
    'document.body&&document.body.appendChild(panel);'
    'var toast=document.createElement("div");toast.id="cereFbToast";toast.style.cssText="position:fixed;bottom:48px;right:10px;z-index:99999;max-width:320px;background:rgba(10,22,38,0.96);color:#22d3ee;border:1px solid #22d3ee;border-radius:8px;padding:7px 10px;font-size:11.5px;display:none;word-break:break-word;box-shadow:0 8px 24px rgba(0,0,0,0.5);";'
    'function showToast(msg){toast.textContent=msg;toast.style.display="block";clearTimeout(showToast._t);showToast._t=setTimeout(function(){toast.style.display="none"},4500)}'
    'document.body&&document.body.appendChild(toast);'
    'var recBanner=document.createElement("div");recBanner.id="cereFbRecBanner";'
    'recBanner.textContent="\\u25CF Recording... speak & pause (or click to stop)";'
    'recBanner.style.cssText="position:fixed;bottom:56px;right:12px;z-index:100001;display:none;background:#7f1d1d;color:#ffe4e6;border:1.5px solid #fb7185;border-radius:999px;padding:6px 12px;font-size:12px;font-weight:700;box-shadow:0 8px 26px rgba(127,29,29,0.55);cursor:pointer;";'
    'recBanner.onclick=stopRec;document.body&&document.body.appendChild(recBanner);'
    'var vfActive=false,rec=null,chunks=[],recStart=0,vbAc=null,pendingDraft=null,lastTargetHover=null,lastTargetMouse=null;'
    'var clipRec=null,clipChunks=[],clipTimer=null,clipDrawTimer=null,clipStream=null,clipDoneCbs=[],lastClipResult=null;'
    'function getIncSnap(){var c=document.getElementById("cereFbSnapChk");return c?!!c.checked:true}'
    'function captureScaledCanvasJpeg(cv,maxW,q){try{var mw=maxW||960,qq=q||0.72;'
    'if(!cv||cv.width<=0||cv.height<=0)return"";'
    'var sc=cv.width>mw?mw/cv.width:1,w=Math.max(1,Math.round(cv.width*sc)),h=Math.max(1,Math.round(cv.height*sc));'
    'var tmp=document.createElement("canvas");tmp.width=w;tmp.height=h;'
    'var ctx=tmp.getContext("2d");if(!ctx)return"";ctx.drawImage(cv,0,0,w,h);'
    'return tmp.toDataURL("image/jpeg",qq)}catch(e){return""}}'
    'function startCanvasClipRec(){if(typeof MediaRecorder==="undefined")return false;lastClipResult=null;'
    'try{var stream=null,fps=12;'
    'if(typeof window.drawOmniSurfaceFrame==="function"){'
    'var vw=Math.max(320,innerWidth||1440),vh=Math.max(320,innerHeight||900),sc=Math.min(1,960/vw);'
    'var off=document.createElement("canvas");off.width=Math.round(vw*sc);off.height=Math.round(vh*sc);'
    'var ctx=off.getContext("2d");if(!ctx||typeof off.captureStream!=="function")return false;'
    'window.drawOmniSurfaceFrame(ctx,off.width,off.height);fps=6;stream=off.captureStream(fps);'
    'clipDrawTimer=setInterval(function(){try{window.drawOmniSurfaceFrame(ctx,off.width,off.height)}catch(e){}},166)}'
    'else{var cvs=document.querySelectorAll("canvas"),cv=null;'
    'for(var i=0;i<cvs.length;i++){if(cvs[i].width>0&&cvs[i].height>0){cv=cvs[i];break}}'
    'if(!cv)return false;'
    'if(cv.width>960){var mw=960,sc2=mw/cv.width,ow=Math.max(1,Math.round(cv.width*sc2)),oh=Math.max(1,Math.round(cv.height*sc2));'
    'var off2=document.createElement("canvas");off2.width=ow;off2.height=oh;'
    'var ctx2=off2.getContext("2d");if(!ctx2||typeof off2.captureStream!=="function")return false;'
    'try{ctx2.drawImage(cv,0,0,ow,oh)}catch(e2){}fps=12;stream=off2.captureStream(fps);'
    'clipDrawTimer=setInterval(function(){try{ctx2.drawImage(cv,0,0,ow,oh)}catch(e3){}},83)}'
    'else{if(typeof cv.captureStream!=="function")return false;stream=cv.captureStream(fps)}}'
    'var mime=(MediaRecorder.isTypeSupported&&MediaRecorder.isTypeSupported("video/webm;codecs=vp8"))?"video/webm;codecs=vp8":"video/webm";'
    'var mr=new MediaRecorder(stream,{mimeType:mime,videoBitsPerSecond:300000});clipRec=mr;clipStream=stream;clipChunks=[];clipDoneCbs=[];'
    'mr.ondataavailable=function(e){if(e.data&&e.data.size>0)clipChunks.push(e.data)};'
    'mr.onstop=function(){if(clipTimer){clearTimeout(clipTimer);clipTimer=null}if(clipDrawTimer){clearInterval(clipDrawTimer);clipDrawTimer=null}'
    'if(clipStream){try{clipStream.getTracks().forEach(function(t){t.stop()})}catch(e){}clipStream=null}'
    'var cbs=clipDoneCbs.slice();clipDoneCbs=[];if(clipRec===mr)clipRec=null;'
    'var blob=new Blob(clipChunks,{type:mr.mimeType||"video/webm"});clipChunks=[];'
    'if(!blob.size||blob.size>5500000){lastClipResult=null;cbs.forEach(function(fn){fn(null)});return}'
    'var fr=new FileReader();fr.onload=function(){var b64=String(fr.result||"").split(",")[1]||"";'
    'var res=b64?{clip_b64:b64,clip_mime:mr.mimeType||"video/webm"}:null;lastClipResult=res;cbs.forEach(function(fn){fn(res)})};'
    'fr.onerror=function(){lastClipResult=null;cbs.forEach(function(fn){fn(null)})};fr.readAsDataURL(blob)};'
    'mr.start(250);clipTimer=setTimeout(function(){if(clipRec&&clipRec.state!=="inactive"){try{clipRec.requestData()}catch(e){}clipRec.stop()}},15000);return true}catch(e){return false}}'
    'function stopCanvasClipRec(cb){if(clipTimer){clearTimeout(clipTimer);clipTimer=null}'
    'if(!clipRec||clipRec.state==="inactive"){if(clipDrawTimer){clearInterval(clipDrawTimer);clipDrawTimer=null}var cached=lastClipResult;lastClipResult=null;if(cb)cb(cached);return}'
    'if(cb)clipDoneCbs.push(cb);try{clipRec.requestData()}catch(e){}try{clipRec.stop()}catch(e){if(cb)cb(null)}}'
    'function buildSnapshot(){var ms=document.getElementById("micStatus"),sp=document.getElementById("statePill"),v=document.querySelector("video"),cv=document.querySelector("canvas");var cdu="";'
    'if(cv&&cv.width>0&&cv.height>0){try{var tmp=captureScaledCanvasJpeg(cv,960,0.72);if(tmp&&tmp.length<440000)cdu=tmp}catch(e){}}'
    'var osState=null;if(typeof window.captureOmniSurfaceState==="function"){try{osState=window.captureOmniSurfaceState()}catch(e){}}'
    'if(!cdu&&typeof window.captureOmniSurfaceVisualSnapshot==="function"){try{var oimg=window.captureOmniSurfaceVisualSnapshot();if(oimg&&oimg.length<400000)cdu=oimg}catch(e){}}'
    'return {url:location.href,isSecureContext:!!window.isSecureContext,mouse:curMouse,hovered_element:curHover,viewport:{w:innerWidth,h:innerHeight},micStatus:ms?ms.textContent:"",statePill:sp?sp.textContent:"",videoReady:v?v.readyState:-1,videoSrc:v?(v.currentSrc||v.src):"",canvas_data_url:cdu,omnisurface_state:osState}}'
    'function setBtnState(isRec,hasClip){var txt=isRec?"\\u23F9 Stop Rec":"\\uD83C\\uDFA4 Feedback";vb.textContent=txt;vb.style.background=isRec?"#6b1429":"rgba(10,22,38,0.92)";vb.style.borderColor=isRec?"#ff6b8b":"#22d3ee";vb.style.color=isRec?"#ffe4ea":"#22d3ee";var rb=document.getElementById("cereFbRecBanner");if(rb){rb.textContent=hasClip?"\\u25CF Recording voice + 15s clip... pause or click to stop":"\\u25CF Recording... speak & pause (or click to stop)";rb.style.display=isRec?"inline-flex":"none"}var tb=document.querySelector(".win-voice-btn");if(tb){tb.textContent=txt;tb.style.background=isRec?"#6b1429":"";tb.style.color=isRec?"#ffe4ea":""}}'
    'function resetVb(){setBtnState(false,false);drawCross(null,-1,-1)}'
    'function stopRec(){if(rec&&rec.state!=="inactive"){var r=rec;rec=null;r.stop()}}'
    'function closePanel(){stopRec();stopCanvasClipRec(function(){});vfActive=false;pendingDraft=null;resetVb();panel.style.display="none"}'
    'function showConfirmPanel(draft){pendingDraft=draft||null;var st=document.getElementById("cereFbStatus"),ti=document.getElementById("cereFbText"),sn=document.getElementById("cereFbSnapOnly");'
    'if(st){if(draft){st.style.display="block";st.textContent=draft.clip_b64?"\\u2713 Recording finished (+ video clip) \\u2014 confirm to send:":"\\u2713 Recording finished \\u2014 confirm to send feedback:";st.style.color="#4ade80"}'
    'else{if(!window.isSecureContext||!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){st.style.display="block";st.innerHTML="";st.style.color="#fde047";'
    'st.appendChild(document.createTextNode("Mic disabled on HTTP \\u2014 "));'
    'var a=document.createElement("a");a.href="https://gpumaster.tail6765ef.ts.net"+(location.pathname.indexOf("/v1/")===0?location.pathname:"/v1/omnisurface")+location.search;'
    'a.textContent="Open HTTPS for Voice";a.style.color="#fde047";a.style.textDecoration="underline";st.appendChild(a)}'
    'else{st.style.display="none";st.textContent=""}}}'
    'if(sn){sn.style.display=draft?"none":"inline-block"}'
    'if(ti){ti.value="";ti.placeholder=draft?"Optional extra note (or press Enter to send)...":"Type feedback (point mouse first)..."}'
    'panel.style.display="flex";if(ti)ti.focus()}'
    'function submitFb(opts){var inc=opts.force_snapshot?true:getIncSnap();var snap=inc?(opts.snapshot||buildSnapshot()):null;'
    'if(inc&&snap){log("dom_snapshot",{url:snap.url,isSecureContext:snap.isSecureContext,mouse:snap.mouse,hovered_element:snap.hovered_element,micStatus:snap.micStatus,statePill:snap.statePill,videoReady:snap.videoReady,videoSrc:snap.videoSrc})}'
    'var payload={session_id:sid,transcript:opts.transcript||"",audio_b64:opts.audio_b64||"",audio_mime:opts.audio_mime||"",url:location.href,mouse:opts.mouse||curMouse,hovered_element:opts.hovered||curHover,mouse_trail:opts.trail||trail.slice(),viewport:{w:innerWidth,h:innerHeight},include_snapshot:inc,snapshot:snap,clip_b64:inc?(opts.clip_b64||""):"",clip_mime:inc?(opts.clip_mime||""):""};'
    'pendingDraft=null;panel.style.display="none";'
    'fetch("/v1/debug/session/voice-feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)})'
    '.then(function(r){return r.json()}).then(function(j){var tag=j.minotes_saved?" (saved to MiNotes)":"";var sn=(j.include_snapshot?" + Snapshot":"")+(j.clip_url?" + Clip":"");showToast("Saved"+sn+tag+": "+(j.transcript||opts.transcript||"Snapshot"))}).catch(function(){showToast("Feedback upload error")})}'
    'function startVoiceRec(){if(rec&&rec.state!=="inactive"){stopRec();return}'
    'if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){showConfirmPanel(null);return}'
    'pendingDraft=null;panel.style.display="none";vfActive=true;trail=[];'
    'navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true}}).then(function(stream){'
    'var mr=new MediaRecorder(stream);rec=mr;chunks=[];recStart=Date.now();var voiceMaxTimer=setTimeout(function(){stopRec()},15000);'
    'var hasClip=startCanvasClipRec();'
    'setBtnState(true,hasClip);showToast(hasClip?"Listening + recording up to 15s clip...":"Listening... point your mouse and speak (auto-stops on pause)");'
    'mr.ondataavailable=function(e){if(e.data&&e.data.size>0)chunks.push(e.data)};'
    'mr.onstop=function(){clearTimeout(voiceMaxTimer);vfActive=false;if(rec===mr)rec=null;resetVb();var rb=document.getElementById("cereFbRecBanner");if(rb)rb.style.display="none";'
    'if(vbAc){try{vbAc.close()}catch(e){}vbAc=null}'
    'var mime=mr.mimeType||"audio/webm";var blob=new Blob(chunks,{type:mime});'
    'stream.getTracks().forEach(function(t){t.stop()});'
    'var snapMouse=lastTargetMouse||curMouse,snapHover=lastTargetHover||curHover,snapTrail=trail.slice(),snapAtStop=buildSnapshot();'
    'var fr=new FileReader();fr.onload=function(){var b64=String(fr.result||"").split(",")[1]||"";'
    'stopCanvasClipRec(function(clipObj){'
    'showConfirmPanel({audio_b64:b64,audio_mime:mime,mouse:snapMouse,hovered:snapHover,trail:snapTrail,snapshot:snapAtStop,clip_b64:clipObj?clipObj.clip_b64:"",clip_mime:clipObj?clipObj.clip_mime:""})})};'
    'fr.readAsDataURL(blob)};'
    'mr.start();'
    'try{var AC=window.AudioContext||window.webkitAudioContext;vbAc=new AC();var src=vbAc.createMediaStreamSource(stream),an=vbAc.createAnalyser();an.fftSize=512;src.connect(an);'
    'var buf=new Uint8Array(an.frequencyBinCount),heard=false;(function checkSilence(){if(!vfActive||mr.state==="inactive")return;an.getByteTimeDomainData(buf);'
    'var sum=0;for(var i=0;i<buf.length;i++){var dv=(buf[i]-128)/128;sum+=dv*dv}var rms=Math.sqrt(sum/buf.length);'
    'if(rms>0.03){heard=true;recStart=Date.now()}else if(heard&&Date.now()-recStart>1600){stopRec();return}requestAnimationFrame(checkSilence)})()}catch(e){}'
    '}).catch(function(err){showToast("Mic unavailable ("+(err&&err.message||"denied")+") — type feedback instead");vfActive=false;resetVb();var rb2=document.getElementById("cereFbRecBanner");if(rb2)rb2.style.display="none";showConfirmPanel(null)})}'
    'function triggerFeedback(){if(rec&&rec.state!=="inactive"){stopRec();return}'
    'if(panel.style.display==="flex"){closePanel();return}'
    'if(navigator.mediaDevices&&navigator.mediaDevices.getUserMedia){startVoiceRec()}else{showConfirmPanel(null)}}'
    'var chkEl=document.getElementById("cereFbSnapChk");if(chkEl)chkEl.onchange=function(){try{localStorage.setItem("cere_fb_include_snap",chkEl.checked?"1":"0")}catch(e){}};'
    'var clBtn=document.getElementById("cereFbClose");if(clBtn)clBtn.onclick=closePanel;'
    'var caBtn=document.getElementById("cereFbCancelBtn");if(caBtn)caBtn.onclick=closePanel;'
    'var snBtn=document.getElementById("cereFbSnapOnly");if(snBtn)snBtn.onclick=function(){submitFb({transcript:"[Snapshot Only]",force_snapshot:true})};'
    'var sdBtn=document.getElementById("cereFbSendBtn");if(sdBtn)sdBtn.onclick=function(){var ti=document.getElementById("cereFbText");var txt=ti?ti.value.trim():"";'
    'if(pendingDraft){var d=pendingDraft;if(txt)d.transcript=txt;submitFb(d);return}'
    'if(!txt&&!getIncSnap()){showToast("Type feedback or check Include Snapshot");return}submitFb({transcript:txt||"[Snapshot Only]"})};'
    'var txIn=document.getElementById("cereFbText");if(txIn)txIn.onkeydown=function(e){if(e.key==="Enter"){e.preventDefault();sdBtn&&sdBtn.click()}else if(e.key==="Escape"){closePanel()}};'
    'window.openCereFeedback=triggerFeedback;'
    'vb.onclick=triggerFeedback;document.body&&document.body.appendChild(vb);'
    "window.addEventListener('keydown',function(e){if(e.altKey&&e.key.toLowerCase()==='v'){e.preventDefault();triggerFeedback()}});"
    'setInterval(flush,1500);'
    "window.addEventListener('pagehide',function(){if(!q.length)return;var batch=q;q=[];var b=JSON.stringify({session_id:sid,events:batch});navigator.sendBeacon&&navigator.sendBeacon('/v1/debug/session/event',b)});"
    # --- autoRecordCanvasSession: lightweight 3D canvas snapshots for CereWorld ---
    'function autoRecordCanvasSession(trig){'
    'if(typeof window.captureOmniSurfaceState==="function")return;'
    'var osEn=true;try{osEn=localStorage.getItem("omnisurface_fr_enabled")!=="0"}catch(e){}'
    'if(!osEn||document.hidden)return;'
    'var cvs=document.querySelectorAll("canvas"),cv=null;'
    'for(var i=0;i<cvs.length;i++){if(cvs[i].width>0&&cvs[i].height>0){cv=cvs[i];break}}'
    'if(!cv)return;var cdu="";'
    'try{var t=captureScaledCanvasJpeg(cv,960,0.72);if(t&&t.length<440000)cdu=t}catch(e){return}'
    'if(!cdu)return;'
    'var payload={session_id:sid,trigger:trig,state:{skin:"cereworld",active_node:"browser",url:location.href,title:document.title,viewport:{w:innerWidth,h:innerHeight},hovered_element:lastTargetHover||curHover,windows:[{kind:"cereworld_canvas",title:document.title||location.pathname,left:0,top:0,width:cv.width,height:cv.height}]},image_data_url:cdu};'
    'fetch("/v1/omnisurface/flight-recorder/record",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)}).catch(function(){})}'
    'var _autoLastFire=0;'
    'setTimeout(function(){autoRecordCanvasSession("boot")},3000);'
    'document.addEventListener("click",function(){var now=Date.now();if(now-_autoLastFire<6000)return;_autoLastFire=now;autoRecordCanvasSession("click")});'
    'setInterval(function(){if(document.hidden)return;var now=Date.now();if(now-_autoLastFire<6000)return;_autoLastFire=now;autoRecordCanvasSession("interval")},12000);'
    '})();</script>'
)


def inject_flight_recorder(html: str) -> str:
    if '<!-- cere-flight-recorder -->' in html:
        return html
    if '</body>' in html:
        return html.replace('</body>', FLIGHT_RECORDER_JS + '</body>', 1)
    return html + FLIGHT_RECORDER_JS


class BrowserRecorderSafetyError(ValueError):
    """Raised when telemetry would violate a safety guard."""


def assert_safe_telemetry_path(path: str | Path) -> Path:
    s = str(path)
    for tok in UNSAFE_TELEMETRY_TOKENS:
        if tok in s:
            raise BrowserRecorderSafetyError(f"unsafe telemetry path (forbidden token): {s}")
    if Path(s).name in FROZEN_BASELINE_FILES:
        raise BrowserRecorderSafetyError(f"refusing to write frozen baseline: {Path(s).name}")
    return Path(s)


def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: ('[redacted]' if str(k).lower() in REDACT_KEYS else _sanitize(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(x) for x in obj]
    if isinstance(obj, str) and len(obj) > MAX_STRING_LEN:
        return obj[:MAX_STRING_LEN]
    return obj


def _ev_field(rec: dict, *keys: str, default=None):
    data = rec.get('data') if isinstance(rec.get('data'), dict) else {}
    for k in keys:
        if k in rec and rec[k] is not None:
            return rec[k]
        if k in data and data[k] is not None:
            return data[k]
    return default


def _is_http_error(rec: dict) -> bool:
    st = _ev_field(rec, 'status')
    return isinstance(st, (int, float)) and not isinstance(st, bool) and st >= 400


def _is_error_event(rec: dict) -> bool:
    return rec.get('kind') in ERROR_KINDS or _is_http_error(rec)


class BrowserSessionRecorder:
    def __init__(self, jsonl_path: Path = Path('/var/lib/axon-forge/telemetry/browser_sessions.jsonl')):
        self.jsonl_path = assert_safe_telemetry_path(jsonl_path)
        self._lock = threading.RLock()

    def record_voice_feedback(
        self,
        session_id: str,
        transcript: str,
        url: str = '',
        mouse: dict | None = None,
        hovered_element: dict | None = None,
        mouse_trail: list[dict] | None = None,
        viewport: dict | None = None,
        client_ip: str = '',
        include_snapshot: bool = True,
        snapshot: dict | None = None,
        snapshot_url: str = '',
        clip_url: str = '',
    ) -> dict:
        """Record a structured 'voice_feedback' event (sanitized) into browser_sessions.jsonl."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError('session_id must be a non-empty string')
        ev = {
            'kind': 'voice_feedback',
            'transcript': str(transcript)[:MAX_STRING_LEN],
            'url': str(url)[:MAX_STRING_LEN],
            'mouse': _sanitize(mouse) if isinstance(mouse, dict) else None,
            'hovered_element': _sanitize(hovered_element) if isinstance(hovered_element, dict) else None,
            'mouse_trail': _sanitize(mouse_trail[-40:]) if isinstance(mouse_trail, list) else [],
            'viewport': _sanitize(viewport) if isinstance(viewport, dict) else None,
            'include_snapshot': bool(include_snapshot),
            'snapshot': _sanitize(snapshot) if (include_snapshot and isinstance(snapshot, dict)) else None,
            'snapshot_url': str(snapshot_url)[:MAX_STRING_LEN] if snapshot_url else '',
            'clip_url': str(clip_url)[:MAX_STRING_LEN] if clip_url else '',
        }
        now = datetime.now(timezone.utc).isoformat()
        rec = _sanitize(ev)
        rec['server_ts_iso'] = now
        rec['session_id'] = session_id
        rec['client_ip'] = client_ip
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(self.jsonl_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        return {'ok': True, 'transcript': rec['transcript'], 'include_snapshot': rec['include_snapshot'], 'snapshot_url': rec['snapshot_url'], 'clip_url': rec['clip_url'], 'session_id': session_id, 'event': rec}

    def record_events(self, session_id: str, events: list[dict], client_ip: str = '') -> dict:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError('session_id must be a non-empty string')
        if not isinstance(events, list):
            raise ValueError('events must be a list of dicts')
        if len(events) > MAX_EVENTS_PER_BATCH:
            raise ValueError(f'batch exceeds {MAX_EVENTS_PER_BATCH} events')
        now = datetime.now(timezone.utc).isoformat()
        lines = []
        for ev in events:
            if not isinstance(ev, dict):
                raise ValueError('each event must be a dict')
            rec = _sanitize(ev)
            rec['server_ts_iso'] = now
            rec['session_id'] = session_id
            rec['client_ip'] = client_ip
            lines.append(json.dumps(rec, ensure_ascii=False))
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(self.jsonl_path, 'a', encoding='utf-8') as f:
                for ln in lines:
                    f.write(ln + '\n')
        return {'ok': True, 'accepted': len(lines), 'session_id': session_id}

    def recent_events(self, limit: int = 100, session_id: str | None = None, errors_only: bool = False, kind: str | None = None) -> list[dict]:
        out: list[dict] = []
        if not self.jsonl_path.exists():
            return out
        with self._lock:
            with open(self.jsonl_path, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if session_id is not None and rec.get('session_id') != session_id:
                        continue
                    if kind is not None and rec.get('kind') != kind:
                        continue
                    if errors_only and not _is_error_event(rec):
                        continue
                    out.append(rec)
        return out[-max(1, limit):]

    def summarize_sessions(self, limit: int = 20) -> dict:
        events = self.recent_events(limit=limit * 10)
        by_sid: dict[str, list[dict]] = {}
        for ev in events:
            by_sid.setdefault(ev.get('session_id', '?'), []).append(ev)
        out = {}
        for sid, evs in by_sid.items():
            errs = sum(1 for e in evs if _is_error_event(e))
            fetch_fail = sum(
                1 for e in evs
                if e.get('kind') == 'fetch_error' or (_ev_field(e, 'ok') is False) or _is_http_error(e)
            )
            last = evs[-1] if evs else {}
            page_loads = [e for e in evs if e.get('kind') == 'page_load']
            pl = page_loads[-1] if page_loads else last
            voice_evs = [e for e in evs if e.get('kind') == 'voice_feedback']
            out[sid] = {
                'url': _ev_field(pl, 'url', default=''),
                'is_secure_context': _ev_field(pl, 'is_secure_context', 'isSecureContext'),
                'has_media_devices': _ev_field(pl, 'has_media_devices', 'hasMediaDevices'),
                'event_count': len(evs),
                'error_count': errs,
                'failed_fetches': fetch_fail,
                'last_event_kind': last.get('kind', ''),
                'latest_ts': last.get('server_ts_iso', ''),
                'voice_feedback_count': len(voice_evs),
                'latest_voice_feedback': _ev_field(voice_evs[-1], 'transcript') if voice_evs else None,
            }
        return out


def _self_test() -> int:
    import tempfile
    fails = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # c1_safety_guards
        try:
            assert_safe_telemetry_path('/tmp/ok.jsonl')
            assert_safe_telemetry_path('/tmp/cere-t4.log')
            print('c1_safety_guards FAIL: did not raise'); fails += 1
        except BrowserRecorderSafetyError:
            pass
        try:
            assert_safe_telemetry_path('/tmp/trainbench_baseline.json')
            print('c1_safety_guards FAIL: baseline not blocked'); fails += 1
        except BrowserRecorderSafetyError:
            pass
        # c2_record_and_redact
        rec = BrowserSessionRecorder(jsonl_path=td / 's.jsonl')
        rec.record_events('s1', [{'kind': 'page_load', 'url': 'https://x', 'password': 'hunter2',
                                  'audio_b64': 'x' * 5000, 'long': 'L' * 1200}])
        raw = (td / 's.jsonl').read_text()
        if 'hunter2' in raw or len(raw) > 2000:
            print('c2_record_and_redact FAIL'); fails += 1
        # c3_recent_and_errors_filter (also checks nested JS data + null status safety)
        rec.record_events('s2', [
            {'kind': 'page_load', 'data': {'url': 'https://gpumaster/v1/mel/talk', 'isSecureContext': True, 'hasMediaDevices': True}},
            {'kind': 'js_error', 'data': {'msg': 'x'}},
            {'kind': 'fetch', 'data': {'status': 200, 'ok': True}},
            {'kind': 'fetch', 'data': {'status': None}},
            {'kind': 'fetch_error', 'data': {'status': 500, 'ok': False}},
        ])
        errs = rec.recent_events(errors_only=True)
        if len(errs) != 2 or errs[0]['kind'] != 'js_error':
            print('c3_recent_and_errors_filter FAIL'); fails += 1
        # c4_session_summary (verifies page_load metadata survives subsequent events!)
        summ = rec.summarize_sessions()
        if (
            's1' not in summ or 's2' not in summ
            or summ['s2']['url'] != 'https://gpumaster/v1/mel/talk'
            or summ['s2']['is_secure_context'] is not True
            or summ['s2']['failed_fetches'] != 1
        ):
            print('c4_session_summary FAIL'); fails += 1
        # c5_inject_idempotent
        h = '<html><body><p>hi</p></body></html>'
        i1 = inject_flight_recorder(h)
        i2 = inject_flight_recorder(i1)
        if i1 != i2 or '<!-- cere-flight-recorder -->' not in i1:
            print('c5_inject_idempotent FAIL'); fails += 1
        # c6_js_recursion_guard_and_hooks
        if '/v1/debug/session/' not in FLIGHT_RECORDER_JS or 'sendBeacon' not in FLIGHT_RECORDER_JS:
            print('c6_js_recursion_guard_and_hooks FAIL'); fails += 1
        # c7_schema_and_limits
        try:
            rec.record_events('s3', [{'k': i} for i in range(MAX_EVENTS_PER_BATCH + 1)])
            print('c7_schema_and_limits FAIL: no limit enforcement'); fails += 1
        except ValueError:
            pass
        # c8_voice_feedback_and_cursor
        vf_res = rec.record_voice_feedback(
            's4', 'the dashboard looks broken', url='https://x/v1/chat',
            mouse={'x': 100, 'y': 200, 'norm_x': 0.5, 'norm_y': 0.4},
            hovered_element={'tag': 'button', 'id': 'submit', 'cls': 'btn', 'txt': 'Submit', 'rect': 80},
            mouse_trail=[{'x': i, 'y': i, 't': i} for i in range(50)],
            viewport={'w': 1920, 'h': 1080}, client_ip='127.0.0.1')
        if not (vf_res.get('ok') and vf_res.get('transcript') == 'the dashboard looks broken' and len(vf_res['event']['mouse_trail']) <= 40):
            print('c8_voice_feedback_and_cursor FAIL: record'); fails += 1
        vf_only = rec.recent_events(kind='voice_feedback')
        if len(vf_only) != 1 or vf_only[0]['kind'] != 'voice_feedback':
            print('c8_voice_feedback_and_cursor FAIL: kind filter'); fails += 1
        summ2 = rec.summarize_sessions()
        if 's4' not in summ2 or summ2['s4']['voice_feedback_count'] < 1 or summ2['s4']['latest_voice_feedback'] is None:
            print('c8_voice_feedback_and_cursor FAIL: summarize'); fails += 1
        if (
            'cereVoiceFbBtn' not in FLIGHT_RECORDER_JS
            or '/v1/debug/session/voice-feedback' not in FLIGHT_RECORDER_JS
            or 'elementFromPoint' not in FLIGHT_RECORDER_JS
            or 'cereFbSnapChk' not in FLIGHT_RECORDER_JS
            or 'cereBugSnapBtn' in FLIGHT_RECORDER_JS
            or 'prompt(' in FLIGHT_RECORDER_JS
        ):
            print('c8_voice_feedback_and_cursor FAIL: js markers'); fails += 1
        print('ALL 8 CHECKS PASS — WrongAcc == 0' if fails == 0 else f'{fails} CHECK(S) FAILED')
    return 0 if fails == 0 else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        raise SystemExit(_self_test())
    print(json.dumps({'ok': True, 'note': 'use --self-test or import'}))