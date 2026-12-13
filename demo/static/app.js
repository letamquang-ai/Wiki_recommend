const $ = id => document.getElementById(id);
let history;
try { history = JSON.parse(sessionStorage.getItem("wikiHistory") || "[]"); if (!Array.isArray(history)) history = []; } catch { history = []; }
history = history.filter(x => x && typeof x.url === "string" && typeof x.title === "string").slice(-50);
let busy = false;
let current = null;
function status(text, error=false) { $("status").textContent=text; $("status").className=error?"error":""; }
function renderHistory() {
  $("history").replaceChildren();
  history.slice().reverse().forEach(item => {
    const li=document.createElement("li"), button=document.createElement("button");
    button.textContent=item.title; button.onclick=()=>openArticle(item.url); button.disabled=busy;
    li.append(button); $("history").append(li);
  });
}
function setBusy(value) {
  busy=value; $("open").disabled=value; $("next").disabled=value||!current; $("reset").disabled=value;
  document.querySelectorAll("#examples button").forEach(b=>b.disabled=value); renderHistory();
}
async function api(path, data) {
  const response=await fetch(path, {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
  const body=await response.json();
  if (!response.ok) throw new Error(body.error?.message || "Request failed. Try again.");
  return body;
}
// The snapshot flattens infoboxes into the article. Prefer the lead when identifiable.
function readingText({title, text}) {
  const name = title.split(" (")[0].replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const lead = new RegExp("(?:^|\\s)((?:The |A |An )?" + name +
    "(?: \\([^)]{1,120}\\))? (?:is|was|are|were) )", "i").exec(text.slice(0, 8000));
  const start = lead ? lead.index : 0;
  const clean = text.slice(start).replace(/\[\s*(?:\d+|[a-z])\s*\]/g, "")
    .replace(/ +([,.;:!?)]|'s\b)/g, "$1").replace(/\( +/g, "(").replace(/ +/g, " ").trim();
  const parts = [];
  let from = 0;
  for (const match of clean.matchAll(/[.!?] (?=[A-Z])/g)) {
    if (match.index - from < 360) continue;
    parts.push(clean.slice(from, match.index + 1));
    from = match.index + 2;
  }
  parts.push(clean.slice(from));
  return parts.join("\n\n");
}
function show(result) {
  current=result.article;
  history=history.filter(x=>x.url!==current.url);
  history.push({url:current.url,title:current.title}); history=history.slice(-50);
  try { sessionStorage.setItem("wikiHistory",JSON.stringify(history)); } catch {}
  $("welcome").hidden=true; $("article").hidden=false;
  $("title").textContent=current.title; $("body").textContent=readingText(current); $("source").href=current.url;
  $("score").textContent=result.recommendation? "TF-IDF cosine similarity · "+result.recommendation.score.toFixed(4):"";
  status(current.source==="dataset"?"Reading from the project collection.":"Reading from Wikipedia.");
  renderHistory();
  window.scrollTo(0,0);
}
async function openArticle(input) {
  if(busy)return; setBusy(true);status("Opening article…");
  try {show(await api("/api/article",{input}));} catch(e){status(e.message,true);} finally{setBusy(false);}
}
$("openForm").onsubmit=e=>{e.preventDefault();openArticle($("query").value);};
$("next").onclick=async()=>{
  if(busy||!current)return;setBusy(true);status("Finding your next article…");
  try{show(await api("/api/next",{history:history.map(x=>x.url),temperature:Number($("temperature").value),method:"tfidf"}));}
  catch(e){status(e.message,true);}finally{setBusy(false);}
};
$("temperature").oninput=()=>{$("tempValue").textContent=Number($("temperature").value).toFixed(2);};
$("reset").onclick=()=>{
  history=[];current=null;try{sessionStorage.removeItem("wikiHistory");}catch{}
  $("query").value="";$("temperature").value="0.2";$("tempValue").textContent="0.20";
  $("article").hidden=true;$("welcome").hidden=false;$("score").textContent="";setBusy(false);status("History cleared. Choose a new starting point.");$("query").focus();window.scrollTo({top:0,behavior:"smooth"});
};
async function init(){
  try{
    const health=await (await fetch("/api/health")).json();
    if(!health.ready)throw new Error(health.message);
    $("dataset").textContent=health.article_count.toLocaleString()+" articles · TF-IDF";
    const examples=await (await fetch("/api/examples")).json();
    examples.forEach(item=>{const b=document.createElement("button");b.textContent=item.title+" ↗";b.onclick=()=>openArticle(item.url);$("examples").append(b);});
    status("Your collection is ready.");
    if(history.length)await openArticle(history[history.length-1].url);
  }catch(e){status(e.message,true);}
}
init();
