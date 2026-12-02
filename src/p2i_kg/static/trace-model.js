// The same projection is used for every model; operation order is the observed
// forward order, not the order of the ontology or of module declarations.
export function indexTrace(snapshot) {
  const observed = snapshot.observed ?? {};
  const steps = (observed.operations ?? []).filter(op => op.graph === 'runtime' && op.executed !== false)
    .sort((a, b) => (a.sequence ?? 0) - (b.sequence ?? 0));
  const byStep = new Map(steps.map((step, index) => [step.id, {step, index}]));
  const modules = new Map((observed.modules ?? []).map(module => [module.id, module]));
  const tensors = new Map((observed.tensors ?? []).map(tensor => [tensor.id, tensor]));
  const io = observed.runtime ?? {};
  const modelInput = new Set(io.input_tensor_ids ?? []);
  const modelOutput = new Set(io.output_tensor_ids ?? []);
  const bindings = snapshot.bindings ?? [];
  const stepsByModule = new Map();
  for (const step of steps) {
    const list = stepsByModule.get(step.parent_module_id) ?? [];
    list.push(step);
    stepsByModule.set(step.parent_module_id, list);
  }

  function tensor(id) {
    const entry = tensors.get(id);
    if (!entry) return {id, producers: [], consumers: [], missing: true};
    return {...entry, input: modelInput.has(id), output: modelOutput.has(id),
      producers: [byStep.get(entry.producer_id)].filter(Boolean),
      consumers: [...new Set(entry.consumer_ids ?? [])].map(key => byStep.get(key)).filter(Boolean),
      capture: snapshot.inspection?.tensors?.[id] ?? null};
  }

  function mappedConcepts(id) {
    // Match the exact owning module or its nearest bound ancestor(s). Do not
    // infer that an unrelated operation implements a paper claim.
    const result = [];
    const visited = new Set();
    let module = modules.get(id);
    while (module && !visited.has(module.id)) {
      visited.add(module.id);
      const exact = bindings.filter(binding => binding.module_path === module.qualified_name);
      for (const binding of exact) if (!result.some(item => item.ontology_id === binding.ontology_id))
        result.push({...binding, inherited: module.id !== id});
      module = modules.get(module.parent_id);
    }
    return result;
  }

  return {steps, byStep, modules, stepsByModule, tensor, mappedConcepts, modelInput, modelOutput};
}

export function tensorGrid(capture) {
  const grid = capture?.grid;
  if (!grid?.values?.length || !Array.isArray(grid.values[0])) return null;
  const rows = grid.values.length, cols = grid.values[0].length;
  if (!cols || rows > 32 || cols > 32 || grid.values.some(row => !Array.isArray(row) || row.length !== cols)) return null;
  const cells = grid.values.flat();
  const finite = cells.filter(Number.isFinite);
  if (!finite.length) return null;
  return {rows, cols, cells, min: Math.min(...finite), max: Math.max(...finite),
    sourceShape: grid.source_shape, reducedAxes: grid.reduced_axes ?? [], spatialAxes: grid.spatial_axes ?? [],
    aggregation: grid.aggregation};
}
