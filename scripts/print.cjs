// Optional PDF export. Requires Playwright with a local Chromium browser.
const {chromium}=require("playwright");
const fs=require("node:fs");
const {pathToFileURL}=require("node:url");
const path=require("node:path");

async function exportPDF(page,name,expected) {
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(path.resolve(name+'.html')).href);
  if(name==='REPORT'){
    for(const ms of ['10','25','100','250','50']){
      await page.selectOption('#budget',ms,{timeout:4000});
      if(!(await page.innerText('#budgetResults')).includes(ms+' ms p95'))throw Error('Budget control failed');
    }
    for(const [selector,target] of [['#probes','#probeResults'],['#placement','#placeResults']]){
      for(const p of ['0','4','16','64','256','1024']){
        await page.selectOption(selector,p,{timeout:4000});
        const body=await page.innerText(target);
        if(!body.includes(p==='0'?'Exact':Number(p).toLocaleString('en-US')+' probes')) throw Error(selector+' failed at '+p);
      }
      await page.selectOption(selector,'64');
    }
  }else{
    for(let i=1;i<expected;i++)await page.keyboard.press('ArrowRight');
    if(!(await page.innerText('article.active')).includes('Which change made the difference?')) throw Error('Slide navigation failed');
  }
  await page.emulateMedia({media:'print'});
  for(const [box,target] of [['toy','fieldView'],['probeButtons','curveText'],['limits','budgetGrid'],['fractions','bound']]){
    const ok=await page.evaluate(([box,target])=>{
      const group=document.getElementById(box);
      const start=group.querySelector('[aria-pressed=true]');
      const states=new Set();
      for(const button of group.children){
        button.click();
        const panel=group.closest('article');
        if(panel.querySelector('.content').getBoundingClientRect().bottom>panel.querySelector('.next').getBoundingClientRect().top)return false;
        states.add(document.getElementById(target).innerHTML);
      }
      start.click();
      return states.size===group.children.length;
    },[box,target]);
    if(!ok)throw Error('Check walkthrough control '+box);
  }
  const dimensions=await page.locator('section,article').evaluateAll(ss=>ss.map(s=>{
    const f=s.querySelector('.next');
    return {
      height:s.offsetHeight,
      overflow:s.scrollHeight>s.offsetHeight+1||s.scrollWidth>s.offsetWidth+1,
      gap:f?Math.round(f.getBoundingClientRect().top-f.previousElementSibling.getBoundingClientRect().bottom):0
    };
  }));
  console.log(name,dimensions);
  const text=await page.innerText('body');
  if(errors.length||/NaN|undefined|Infinity/.test(text)||dimensions.length!==expected||dimensions.some(d=>d.overflow||d.gap<0))
    throw Error(errors.join(', ')||'Check layout and numbers');
  const pdf=await page.pdf({preferCSSPageSize:true,printBackground:true});
  const count=(pdf.toString('latin1').match(/\/Type\s*\/Page\b/g)||[]).length;
  if(count!==(name==='REPORT'?17:expected))throw Error('Unexpected printed page count '+count);
  fs.writeFileSync(name+'.pdf',pdf);
}
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROME_BIN||undefined,args:['--disable-gpu','--disable-dev-shm-usage']});
  try {
    for(const [name,expected] of [['REPORT',28],['SLIDES',22]]) {
      const page=await browser.newPage({viewport:{width:1280,height:720}});
      await exportPDF(page,name,expected);
      await page.close();
    }
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
