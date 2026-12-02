import {indexTrace, tensorGrid} from './trace-model.js?v=neon-v1';

const esc = value => String(value ?? '').replace(/[&<>"']/g, char =>
  ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'})[char]);
const fmt = new Intl.NumberFormat('ko', {maximumSignificantDigits: 5});
const number = value => Number.isFinite(value) ? fmt.format(value) : '—';
const shape = dims => Array.isArray(dims) ? (dims.length ? dims.join(' × ') : '스칼라') : '미기록';
const opName = step => step?.display_name ?? step?.op_type ?? '미기록';
const shortOp = step => opName(step).replace(/^aten\./, '').replace(/\.default$/, '');
const stepButton = ({step,index}) =>
  `<button type="button" class="trace-link" data-trace-step="${esc(step.id)}">${index + 1} · ${esc(shortOp(step))}</button>`;

export function createTraceWorkspace(dialog, {readSnapshot, labels, onConcept}) {
  const get = selector => dialog.querySelector(selector);
  const title = get('#trace-title'), body = get('#trace-body'), scope = get('#trace-scope');
  let request = 0, trace, node, current, tensorId = '', visible = [];
  const list = () => get('#trace-steps');
  const focusStep = () => list()?.querySelector('.is-active')?.focus();
  dialog.addEventListener('close', () => { request++; trace = null; });

  function tensorButtons(ids) {
    return ids.map(id => {
      const t = trace.tensor(id);
      return `<button type="button" class="trace-tensor" data-trace-tensor="${esc(id)}" aria-pressed="${id === tensorId}"><b>${esc(id)}</b><span>${esc(shape(t.shape))}</span><small>${t.input ? '모델 입력' : t.output ? '모델 출력' : esc(t.dtype?.replace('torch.', '') ?? '미기록')}</small></button>`;
    }).join('') || '<span class="trace-muted">기록 없음</span>';
  }

  function renderTensor() {
    const box = get('#trace-tensor-detail');
    if (!tensorId) { box.innerHTML = '<p class="trace-muted">입력 또는 출력 텐서를 선택하면 상세 정보가 여기에 표시됩니다.</p>'; return; }
    const t = trace.tensor(tensorId), c = t.capture;
    const g = tensorGrid(c);
    const aliases = t.alias_of ? ` · 별칭 ${esc(t.alias_of)}` : '';
    const scale = g ? Math.max(g.max - g.min, Number.EPSILON) : 1;
    const map = g ? `<figure class="trace-heat">
      <figcaption>관측 텐서 · ${g.rows} × ${g.cols} 셀
        <small>${g.reducedAxes.length ? '축 '+esc(g.reducedAxes.join(', '))+' 축약 · ' : ''}${g.spatialAxes.length ? '표시 축 '+esc(g.spatialAxes.join(', '))+' · ' : ''}${g.aggregation === 'mean' ? '셀 평균 · ' : ''}색상 범위는 이 텐서 기준</small>
      </figcaption>
      <div class="trace-grid" role="img" aria-label="관측값 히트맵" style="--cols:${g.cols}">${g.cells.map((v,i) =>
        `<span style="--level:${Number.isFinite(v) ? ((v-g.min)/scale).toFixed(4) : 0}" data-value="${Number.isFinite(v)}" title="[${Math.floor(i/g.cols)}, ${i%g.cols}] ${number(v)}"></span>`).join('')}</div>
      <div class="trace-scale"><span>${number(g.min)}</span><i></i><span>${number(g.max)}</span></div>
    </figure>` : '';
    const values = Array.isArray(c?.values) && c.values.length ? `<p class="trace-muted">저장된 값: ${esc(c.values.slice(0,32).map(number).join(', '))}</p>` : '';
    box.innerHTML = `<h4>${esc(t.id)} <small>${esc(shape(t.shape))} · ${esc(t.dtype ?? '미기록')}${aliases}</small></h4>
      ${c ? `<div class="trace-stats">${[['최소',c.min],['최대',c.max],['평균',c.mean],['표준편차',c.std]].map(([key,value])=>`<span>${key}<b>${number(value)}</b></span>`).join('')}</div>${map}${values}` : '<p class="trace-muted">이 추적에서는 이 텐서의 수치를 저장하지 않았습니다. 모양과 연결은 탐색할 수 있습니다.</p>'}
      <dl class="trace-links"><dt>생성</dt><dd>${t.input ? '모델 입력' : t.producers.map(stepButton).join('') || '이 추적에 생산 연산 없음'}</dd>
      <dt>사용</dt><dd>${t.consumers.map(stepButton).join('')}${t.output ? '<span>모델 출력</span>' : !t.consumers.length ? '이 추적에 소비 연산 없음' : ''}</dd></dl>`;
  }

  function renderStep() {
    const target = get('#trace-step-detail'), item = trace.byStep.get(current);
    if (!item) { target.innerHTML = '<p class="trace-muted">선택할 실행 단계가 없습니다.</p>'; get('#trace-position').textContent='0 / 0'; get('[data-trace-move="-1"]').disabled=true; get('[data-trace-move="1"]').disabled=true; get('#trace-scrub').disabled=true; return; }
    const {step,index} = item;
    const mod = trace.modules.get(step.parent_module_id);
    const links = trace.mappedConcepts(step.parent_module_id);
    const src = step.source?.file?.split(/[\\/]/).at(-1);
    target.innerHTML = `<div class="trace-op-heading"><span class="eyebrow">STEP ${String(index+1).padStart(2,'0')}</span>
      <h3>${esc(opName(step))}</h3><p>${esc(mod?.qualified_name || mod?.class_name || '모듈 미기록')}${src ? ' · '+esc(src)+':'+esc(step.source.line ?? '?') : ''}</p></div>
      ${links.length ? `<div class="trace-concepts">${links.map(b=>`<button type="button" class="trace-link" data-trace-concept="${esc(b.ontology_id)}" title="${esc(b.module_path)}${b.inherited?' · 상위 모듈 매핑':''}">${esc(labels(b.ontology_id))} ↗</button>`).join('')}</div>` : ''}
      <div class="trace-io"><section><h4>입력</h4>${tensorButtons(step.input_tensor_ids ?? [])}</section><section><h4>출력</h4>${tensorButtons(step.output_tensor_ids ?? [])}</section></div>
      <section id="trace-tensor-detail"></section>`;
    const position = visible.findIndex(s => s.id === current);
    get('#trace-position').textContent = `${index+1} / ${trace.steps.length}`;
    const slider=get('#trace-scrub'); slider.disabled=false; slider.value=position;
    slider.setAttribute('aria-valuetext', `전체 ${trace.steps.length}단계 중 ${index+1}단계: ${opName(step)}`);
    get('[data-trace-move="-1"]').disabled=position<=0;
    get('[data-trace-move="1"]').disabled=position===visible.length-1;
    renderTensor();
  }

  function pickStep(id, {focus=false, scroll=true, carry=''}={}) {
    const currentStep = trace.byStep.get(id)?.step;
    if (!currentStep) return;
    if (!visible.some(step => step.id === id)) { get('#trace-module').value=''; refresh(id); }
    current=id;
    const outputs=currentStep.output_tensor_ids ?? [], inputs=currentStep.input_tensor_ids ?? [];
    tensorId=outputs.includes(carry)||inputs.includes(carry) ? carry :
      [...outputs,...inputs].find(key=>trace.tensor(key).capture?.grid) ?? outputs[0] ?? inputs[0] ?? '';
    for (const row of list().querySelectorAll('button')) {
      const active=row.dataset.traceStep===id; row.classList.toggle('is-active', active);
      if (active) row.setAttribute('aria-current','step'); else row.removeAttribute('aria-current');
    }
    renderStep();
    if (scroll) list().querySelector('.is-active')?.scrollIntoView({block:'nearest',inline:'nearest'});
    if (focus) focusStep();
  }

  function refresh(preferred=current) {
    const moduleId=get('#trace-module').value;
    visible=moduleId ? trace.stepsByModule.get(moduleId) ?? [] : trace.steps;
    get('#trace-scrub').max=Math.max(0,visible.length-1);
    list().innerHTML=visible.map(step=> {
      const module=trace.modules.get(step.parent_module_id);
      return `<button type="button" data-trace-step="${esc(step.id)}"><span>${trace.byStep.get(step.id).index+1}</span><b>${esc(shortOp(step))}</b><small>${esc(module?.qualified_name || module?.class_name || '모듈 미기록')}</small></button>`;
    }).join('');
    const next=visible.find(step=>step.id===preferred) ?? visible[0];
    if (next) pickStep(next.id,{scroll:false}); else {current=null;renderStep();}
  }

  function draw(snapshot) {
    trace=indexTrace(snapshot); current=null;
    body.innerHTML=`<div class="trace-overview">
      <span><b>${trace.steps.length}</b> 관측 연산</span><span><b>${trace.modules.size}</b> 모듈</span>
      <span><b>${trace.modelInput.size}</b> 입력 / <b>${trace.modelOutput.size}</b> 출력 텐서</span>
      <span class="trace-muted">고정 예제 · 모델 수정 없이 기록 탐색</span></div>
      <div class="trace-layout">
        <aside class="trace-sidebar"><label>모듈로 좁히기 <select id="trace-module"><option value="">전체 연산</option>${[...trace.stepsByModule].filter(([id])=>id).map(([id,steps])=>`<option value="${esc(id)}">${esc(trace.modules.get(id)?.qualified_name || trace.modules.get(id)?.class_name || id)} (${steps.length})</option>`).join('')}</select></label><div id="trace-steps" aria-label="실행 연산 목록"></div></aside>
        <div class="trace-stage"><div class="trace-navigation" aria-label="실행 단계 이동"><button type="button" data-trace-move="-1" aria-label="이전 단계">←</button><input type="range" id="trace-scrub" min="0" value="0" aria-label="실행 단계"><button type="button" data-trace-move="1" aria-label="다음 단계">→</button><output id="trace-position"></output></div><div id="trace-step-detail"></div></div>
      </div>`;
    refresh();
  }

  dialog.addEventListener('change', event=> { if (event.target.id==='trace-module') refresh(); });
  dialog.addEventListener('input', event=> { if (event.target.id==='trace-scrub') pickStep(visible[Number(event.target.value)]?.id); });
  dialog.addEventListener('click', event=> {
    if (!trace) return;
    const step=event.target.closest('[data-trace-step]');
    const move=event.target.closest('[data-trace-move]');
    const tensor=event.target.closest('[data-trace-tensor]');
    const concept=event.target.closest('[data-trace-concept]');
    if (step) pickStep(step.dataset.traceStep,{focus:!list().contains(step),carry:tensorId});
    if (move) pickStep(visible[visible.findIndex(s=>s.id===current)+Number(move.dataset.traceMove)]?.id);
    if (tensor) {
      tensorId=tensor.dataset.traceTensor;
      for (const button of get('#trace-step-detail').querySelectorAll('[data-trace-tensor]'))
        button.setAttribute('aria-pressed',String(button.dataset.traceTensor===tensorId));
      renderTensor();
    }
    if (concept) {dialog.close();onConcept(concept.dataset.traceConcept);}
  });
  return { async open(model) {
    trace=null;node=model;const token=++request;
    title.textContent=model.label;scope.textContent=(model.runtime_note ? model.runtime_note+' ' : '')+
      '학습된 모델의 성능이 아니라 무작위 초기화된 예제의 실제 순전파 기록입니다.';
    body.innerHTML='<p role="status" class="trace-placeholder">모델 실행 기록을 불러오는 중…</p>';
    if(!dialog.open)dialog.showModal();
    try {
      const snapshot=await readSnapshot(node.id);
      if(token!==request||!dialog.open)return;
      if(snapshot.runtime_id!==model.runtime_id)throw Error('선택한 모델과 실행 기록이 일치하지 않습니다.');
      draw(snapshot);
    } catch(error) {
      if(token===request && dialog.open) {
        const message=document.createElement('p'); message.className='trace-placeholder'; message.setAttribute('role','status');
        message.textContent=error.message; body.replaceChildren(message);
      }
    }
  }};
}
