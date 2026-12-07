import { getWorkflowMetadata, sleep } from 'workflow';
import { claim, initialize, advance, finalize, fail, cleanup } from './steps';

export async function draw(id: string, owner?: string) {
  'use workflow';
  // Runs dispatched before ownership was tracked have no owner argument.
  if (owner && !(await claim(id, owner, getWorkflowMetadata().workflowRunId))) return;
  console.log('Drawing workflow started', id);
  try {
    await initialize(id);
    // Each wait is durable; no Function stays open waiting for Tinker.
    while (!(await advance(id))) await sleep('3s');
    await finalize(id);
  } catch {
    await fail(id);
  } finally {
    await cleanup(id);
  }
}
