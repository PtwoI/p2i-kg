import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import {indexTrace,tensorGrid} from '../src/p2i_kg/static/trace-model.js';

const load = path => JSON.parse(readFileSync(new URL(path, import.meta.url)));
const catalog = load('../src/p2i_kg/catalog.json');
test('Every catalog model has a navigable, observed forward graph in its canonical snapshot', () => {
  for (const node of catalog.nodes.filter(node => node.kind === 'model')) {
    const snapshot = load('../model-archive/snapshots/'+node.runtime_id+'.json');
    assert.equal(snapshot.model_id,node.id);
    const trace = indexTrace(snapshot);
    assert.ok(trace.steps.length>0,node.id);
    assert.ok(trace.modelInput.size>0,node.id);
    assert.ok(trace.modelOutput.size>0,node.id);
    assert.ok(trace.steps.every((op,i,all)=> i===0 || all[i-1].sequence<=op.sequence),node.id);
    assert.equal([...trace.stepsByModule.values()].reduce((sum, list)=>sum+list.length,0),trace.steps.length,node.id);
    let connected=0;
    for (const step of trace.steps) {
      for (const id of [...step.input_tensor_ids,...step.output_tensor_ids]) {
        const tensor = trace.tensor(id);
        assert.ok(!tensor.missing,node.id+':'+id);
        if (tensor.producers.length && tensor.consumers.length) connected++;
      }
    }
    assert.ok(connected>0,node.id);
  }
});

test('The tensor heatmap never manufactures values when capture is omitted', () => {
  assert.equal(tensorGrid(null),null);
  assert.equal(tensorGrid({grid:{values:[[null,null]]}}),null);
  const grid=tensorGrid({grid:{values:[[0,-2],[null,3]],reduced_axes:[0],spatial_axes:[1,2]}});
  assert.deepEqual([grid.min,grid.max,grid.reducedAxes,grid.cells],[-2,3,[0],[0,-2,null,3]]);
});

test('Ontology concepts come only from recorded module bindings and ancestors', () => {
  const trace=indexTrace({
    observed:{modules:[{id:'parent',qualified_name:'block'},{id:'leaf',qualified_name:'block.layer',parent_id:'parent'},{id:'other',qualified_name:'other'}]},
    bindings:[{ontology_id:'component:block',module_path:'block'},{ontology_id:'component:layer',module_path:'block.layer'}]
  });
  assert.deepEqual(trace.mappedConcepts('leaf').map(b=>[b.ontology_id,b.inherited]),[['component:layer',false],['component:block',true]]);
  assert.deepEqual(trace.mappedConcepts('other'),[]);
});
