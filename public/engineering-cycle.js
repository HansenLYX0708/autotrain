const target=new URLSearchParams(location.search).get("target");
const accept=document.querySelector("#confirm"),log=document.querySelector("#log");
let pending;
async function post(path,body,method="POST"){
  const res=await fetch("/api/"+path,{method,headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const result=await res.json();
  if(!res.ok)throw Error(result.error||res.status);
  return result;
}
if(window.opener&&["http://localhost:7860","http://127.0.0.1:7860"].includes(target)){
  window.addEventListener("message",event=>{
    if(pending||event.origin!==target||event.source!==window.opener||event.data?.source!=="agenttest-cycle")return;
    pending=event.data;
    if(pending.action==="train"){
      accept.textContent="确认逐轮训练与独立评测 / Start training & evaluation";
      log.textContent="保持此页打开。关闭页面不会停止正在运行的任务；再次打开同一计划可继续。失败后停止后续轮次。";
    }
    document.querySelector("#summary").textContent=JSON.stringify(pending,null,2);
    accept.disabled=false;
  });
  window.opener.postMessage({source:"autotrain-cycle-ready"},target);
}
accept.onclick=async()=>{
  accept.disabled=true;
  log.textContent="正在核对…";
  try{
    if(pending.action==="train"){
      if(!navigator.locks)throw Error("Browser requires Web Locks");
      await navigator.locks.request("engineering-training",{ifAvailable:true},async lock=>{
        if(!lock)throw Error("Another experiment is active in this browser");
        const {projectId,model,dataset,gpu,rounds,sourceLink}=pending;
        if(!rounds.length||rounds.length>10)throw Error("Invalid round count");
        for(const {config,name} of rounds){
          const spec={projectId,model,dataset,gpu,config,name,framework:pending.framework};
          if(sourceLink){
            const link=await post("engineering-link",{projectId,set:sourceLink.set,datasetId:dataset.id});
            if(Object.keys(sourceLink).some(k=>link[k]!==sourceLink[k]))throw Error("Annotation or dataset changed");
          }
          for(;;){
            const row=await post("engineering-round",spec);
            log.textContent=`${name} · ${row.state}`;
            if(row.state==="complete")break;
            if(row.state==="new"){
              await post("training-jobs",{name,projectId,modelId:model.id,datasetId:dataset.id,configId:config.id,gpuIds:gpu,doEval:true});
            }else if(row.state==="pending"){
              await post("training-jobs/"+encodeURIComponent(row.id),{status:"running"},"PUT");
            }else if(row.state==="evaluate"){
              await post("validation-jobs",{type:row.kind,runImmediately:true,trainingJobId:row.id,projectId,
                configPath:row.configPath,weightsPath:row.weightsPath,name:name+"_eval"});
            }else if(!["running","evaluating"].includes(row.state))throw Error(`${name} · ${row.state}`);
            await new Promise(resolve=>setTimeout(resolve,5000));
          }
        }
        const res=await fetch("/api/engineering-catalog",{cache:"no-store"});
        if(!res.ok)throw Error("Refresh catalog");
        const {data}=await res.json();
        const jobs=data.jobs.filter(j=>rounds.some(r=>r.name===j.name)&&j.projectId===projectId);
        const validations=data.validations.filter(v=>jobs.some(j=>j.id===v.trainingJobId&&v.name===j.name+"_eval"))
          .map(v=>({...v,frames:[],errors:null,errorsTruncated:true}));
        window.opener?.postMessage({source:"autotrain-cycle-result",result:{jobs,validations}},target);
        log.textContent="已完成。返回工程中心查看择优结果；如页面已关闭，可重新同步目录。";
      });
      return;
    }
    if(pending.action!=="progress")throw Error("Unknown action");
    const result=await post("engineering-link",pending);
    window.opener.postMessage({source:"autotrain-cycle-result",result},target);
    log.textContent=`已发送 / Sent · ${result.reviewed} / ${result.hashes.length}`;
  }catch(e){log.textContent=e.message;accept.disabled=false;}
};
