import assert from 'node:assert/strict';
const {chromium}=await import(process.env.P2I_PLAYWRIGHT_MODULE??'playwright');
const browser=await chromium.launch({headless:true,args:['--no-sandbox'],executablePath:process.env.CHROMIUM_EXECUTABLE});
const desktop=await browser.newPage({viewport:{width:1440,height:1000}});
const errors=[];
try{
 const url=process.env.P2I_TRACE_VIEWER_URL??'http://127.0.0.1:8023/apps/p2imap/';
 const base=new URL('catalog.json',url);
 const catalog=await (await desktop.request.get(base.href)).json();
 const models=catalog.nodes.filter(node=>node.kind==='model');
 desktop.on('pageerror',error=>errors.push(String(error)));
 await desktop.goto(url);
 const dialog=desktop.locator('#trace-panel');
 for (const model of models) {
  await desktop.locator('#model-select').selectOption(model.id);
  await desktop.locator('#open-trace').click();
  await dialog.locator('#trace-scrub').waitFor();
  assert.equal(await dialog.locator('#trace-title').textContent(),model.label);
  assert.ok(await dialog.locator('#trace-steps button').count(),model.id);
  assert.ok(await dialog.locator('.trace-tensor').count(),model.id);
  await dialog.locator('[data-close]').click();
 }
 for (const name of ['model:transformer','model:lstm','model:vit','model:ddpm','model:gcn','model:mamba','model:dqn']) {
  if (!models.some(model=>model.id===name)) continue;
  await desktop.locator('#model-select').selectOption(name);
  await desktop.locator('#open-trace').click();
  await dialog.locator('#trace-scrub').waitFor();
  const first=await dialog.locator('#trace-position').textContent();
  await dialog.getByRole('button',{name:'다음 단계',exact:true}).click();
  assert.notEqual(await dialog.locator('#trace-position').textContent(),first);
  await dialog.getByRole('button',{name:'이전 단계',exact:true}).click();
  assert.equal(await dialog.locator('#trace-position').textContent(),first);
  const stepId=await dialog.locator('#trace-steps .is-active').getAttribute('data-trace-step');
  const linked=dialog.locator('.trace-links button:not([data-trace-step="'+stepId+'"])').first();
  if(await linked.count()) {await linked.click(); assert.notEqual(await dialog.locator('#trace-position').textContent(),first);}
  await dialog.locator('#trace-module').selectOption({index:1});
  assert.ok(await dialog.locator('#trace-steps > button').count());
  await dialog.locator('#trace-module').selectOption({index:0});
  await desktop.keyboard.press('Escape');
 }
 const mobile=await browser.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true,deviceScaleFactor:1});
 mobile.on('pageerror',error=>errors.push(String(error)));
 await mobile.goto(new URL('?model=transformer',url).href);
 await mobile.locator('#open-trace').tap();
 await mobile.locator('#trace-scrub').waitFor();
 assert.ok(await mobile.locator('.trace-grid span[data-value=true]').count());
 assert.equal(await mobile.locator('#trace-panel').evaluate(d=>d.scrollWidth<=d.clientWidth+1),true);
 if(process.env.P2I_TRACE_SCREENSHOT) await mobile.screenshot({path:process.env.P2I_TRACE_SCREENSHOT});
 assert.deepEqual(errors,[]);
 console.log(`${models.length}/${models.length} model dialogs; step, tensor dependency, module filter and mobile heatmap verified`);
}finally{await browser.close();}
