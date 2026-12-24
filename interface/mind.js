// AETHERION mind: goal -> plan -> specialist roles (with code, memory, web search) -> review -> lessons.
// The reasoning model is Claude, through the artifact's "sample" capability. The loop, roles, tools and memory are ours.
const ROLES = ["architect","researcher","engineer","mathematician","quantum researcher","neuroscientist","causal analyst","software engineer"];

// Model-written code runs in a separate worker: no page access, network functions removed, 5 second limit.
function runCode(code){
  const source = `self.fetch=self.XMLHttpRequest=self.WebSocket=self.EventSource=self.importScripts=self.Worker=undefined;
onmessage=async e=>{const out=[];console.log=(...a)=>out.push(a.map(v=>typeof v==="string"?v:JSON.stringify(v)).join(" "));
try{const r=await new (Object.getPrototypeOf(async()=>{}).constructor)(e.data)();if(r!==undefined)console.log(r);postMessage({ok:true,output:out.join("\\n").slice(0,4000)});}
catch(err){postMessage({ok:false,output:(out.join("\\n")+"\\n"+err).slice(0,4000)});}};`;
  return new Promise(resolve=>{
    let worker, url;
    const end = result => {clearTimeout(timer); worker&&worker.terminate(); url&&URL.revokeObjectURL(url); resolve(result);};
    const timer = setTimeout(()=>end({ok:false,output:"stopped: ran longer than 5 seconds"}),5000);
    try{ url=URL.createObjectURL(new Blob([source],{type:"text/javascript"})); worker=new Worker(url);
      worker.onmessage=e=>end(e.data); worker.onerror=e=>end({ok:false,output:String(e.message)}); worker.postMessage(String(code)); }
    catch(err){ end({ok:false,output:"cannot run code here: "+err}); }
  });
}

// deps: sample, store {load(), save(list)}, log(who,text), signal, search (bool)
async function runAgent(goal, deps){
  const {sample, store, log, signal} = deps, lessons = await store.load();
  const past = lessons.length ? "Lessons from earlier goals:\n- "+lessons.slice(-12).join("\n- ") : "No earlier lessons.";
  const ask = (prompt, extra={}) => {if(signal.aborted) throw new Error("stopped"); return sample(prompt,{signal,cache:false,...extra});};
  const json = prompt => {if(signal.aborted) throw new Error("stopped"); return sample.json(prompt,{signal,cache:false});};

  log("memory", past);
  const plan = await json(`You are the chief architect of a research agent. Goal: ${JSON.stringify(goal)}\n${past}
Make 2 to 5 concrete steps. Each step has "role" (one of ${ROLES.join(", ")}), "task", and "search" (true only if it needs current facts from the web).
Reply with JSON only: {"understanding": "...", "steps": [{"role":"...","task":"...","search":false}], "success_test": "how to check the goal is met"}`);
  const steps = (Array.isArray(plan.steps)?plan.steps:[]).slice(0,5);
  if(!steps.length) throw new Error("no plan was produced");
  log("architect", `${plan.understanding}\n\nPlan:\n${steps.map((s,i)=>`${i+1}. ${s.role}: ${s.task}`).join("\n")}\n\nSuccess test: ${plan.success_test}`);

  const tools=[{name:"run_javascript",description:"Run JavaScript and get console output and the return value. Use it to calculate, simulate and test. No network, no files.",
    inputSchema:{type:"object",properties:{code:{type:"string"}},required:["code"]},
    execute:async({code})=>{log("code",code); const r=await runCode(code); log(r.ok?"result":"error",r.output||"(no output)"); return r;}}];
  const done=[];
  for(const [i,step] of steps.entries()){
    const context=`Goal: ${goal}\nYour role: ${step.role}. Task ${i+1}: ${step.task}\nEarlier work:\n${done.join("\n\n").slice(-12000)||"none"}\n`;
    const work = async (note="") => {
      if(step.search && deps.search){
        const r=await ask(context+note+"Search the web, then report findings with what is proven and what is not.",{webSearch:true});
        return r.text+(r.sources?.length?"\nSources:\n"+r.sources.map(s=>s.url).join("\n"):"");
      }
      return (await ask(context+note+"Do the task. If code can check a claim or build the thing, write and run it. Report what you did and what the results actually showed. Plain text.",{tools})).text;
    };
    let output=await work(); log(step.role,output);
    const review=await json(`You are a skeptical reviewer. Task: ${step.task}\nWork:\n${output.slice(0,8000)}
Find errors, unsupported claims and untested code. Reply with JSON only: {"pass": true or false, "problems": "short text"}`);
    log("reviewer",(review.pass?"Passed. ":"Rejected. ")+review.problems);
    if(!review.pass){ output=await work(`A reviewer rejected the last attempt: ${review.problems}\nLast attempt:\n${output.slice(0,4000)}\nFix it. `); log(step.role+" (second try)",output); }
    done.push(`Task ${i+1} (${step.role}): ${output}\nFirst review: ${review.pass?"passed":"rejected: "+review.problems}`);
  }
  const report=(await ask(`Goal: ${goal}\nSuccess test: ${plan.success_test}\nWork:\n${done.join("\n\n").slice(-16000)}
Write the final answer in plain text: the result, whether the success test was met, and what remains uncertain or unfinished.`)).text;
  log("report",report);
  const learned=await json(`From this work give at most 2 short reusable lessons about how to work better (not facts about the topic). Reply with JSON only: {"lessons":["..."]}\n${done.join("\n\n").slice(-8000)}`);
  const fresh=(Array.isArray(learned.lessons)?learned.lessons:[]).slice(0,2).map(String);
  await store.save([...lessons,...fresh].slice(-40));
  log("memory","Saved lessons:\n- "+(fresh.join("\n- ")||"none"));
  return report;
}
if(typeof module!=="undefined") module.exports={runAgent,runCode};
