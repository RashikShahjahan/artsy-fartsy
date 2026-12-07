import assert from 'node:assert/strict';
import { test, mock } from 'node:test';
import { createHash } from 'node:crypto';
import { registerHooks } from 'node:module';

// Exercise the production workflow steps with network services replaced at their boundary.
const records = new Map(), locks = new Map(), boxes = new Map(), creations = [], events = [];
let now = Date.now(), failReservation, failClaim;
const redis = {
  hgetall: async key => records.get(key) || null,
  hset: async (key, value) => records.set(key, { ...records.get(key), ...value }),
  eval: async (script, keys, args) => {
    if (keys[0].startsWith('artsy:active:')) {
      if (locks.get(keys[0]) === args[0]) return Number(locks.delete(keys[0]));
      return 0;
    }
    const value = records.get(keys[0]) || {};
    if (script.includes("'ZADD'")) {
      if (failReservation === 'before') throw new Error('Redis unavailable');
      if (records.has(keys[0])) return 2;
      if (locks.has(keys[1])) return 0;
      for (let i = 3; i < args.length; i += 2) {
        try { value[args[i]] = JSON.parse(args[i + 1]); }
        catch { value[args[i]] = args[i + 1]; }
      }
      records.set(keys[0], value);
      locks.set(keys[1], args[0]);
      if (failReservation === 'after') throw new Error('Redis reply lost');
      return 1;
    }
    if (script.includes("'TIME'")) {
      if (value.state !== 'queued' || value.dispatchAfter === undefined) return 0;
      if (locks.get(keys[1]) !== args[0]) { value.state = 'failed'; return 0; }
      if (value.runId || value.dispatchAfter > now) return 0;
      value.dispatchAfter = now + 15000;
      return 1;
    }
    if (script.includes("'EXPIRE'")) {
      if (failClaim) throw new Error('Redis unavailable');
      if (value.state !== 'queued' || value.owner !== args[1] ||
          locks.get(keys[1]) !== args[0] || (value.runId && value.runId !== args[2])) return 0;
      value.runId = args[2];
      return 1;
    }
    if (script.includes("'HEXISTS'")) {
      if (value.state !== 'queued' || value.runId) return 0;
      value.state = 'failed';
      if (locks.get(keys[1]) === args[0]) return Number(locks.delete(keys[1]));
      return 0;
    }
    for (let i = 0; i < args.length; i += 2) {
      if (args[i] === 'state' && value.state === 'cancelled') continue;
      try { value[args[i]] = JSON.parse(args[i + 1]); }
      catch { value[args[i]] = args[i + 1]; }
    }
    records.set(keys[0], value);
    events.push('persist');
    return 1;
  },
};
mock.module('@upstash/redis', { namedExports: { Redis: { fromEnv: () => redis } } });
mock.module('@vercel/blob', { namedExports: {
  put: async (pathname, data, options) => { assert.equal(options.access, 'private'); return { pathname }; },
  get: async () => null,
} });
const makeBox = name => {
  const files = new Map();
  const value = {
    name, files, stopped: false,
    writeFiles: async writes => { for (const f of writes) { files.set(f.path, f.content); if (f.path.includes('reply-')) events.push('acknowledge'); } },
    readFileToBuffer: async ({ path }) => files.get(path) || null,
    runCommand: async options => { value.lastCommand = options; return { cmdId: 'command', exitCode: 0 }; },
    getCommand: async () => ({ exitCode: null }),
    stop: async () => { value.stopped = true; },
  };
  boxes.set(name, value);
  return value;
};
mock.module('@vercel/sandbox', { namedExports: { Sandbox: {
  getOrCreate: async options => { creations.push(options); return boxes.get(options.name) || makeBox(options.name); },
  get: async ({ name }) => boxes.get(name),
} } });
const { initialize, advance, finalize, cleanup, claim } = await import('../../workflows/steps.ts');
const { patch } = await import('../../lib/server/store.ts');
const id = 'a'.repeat(32), key = `artsy:job:${id}`;
const data = (box, name, value) => box.files.set(`/vercel/sandbox/job/${name}`, Buffer.from(JSON.stringify(value)));
const sha = value => createHash('sha256').update(value).digest('hex');

test('job runs the Python agent separately from credential-free, network-denied code execution', async () => {
  process.env.ARTSY_SANDBOX_IMAGE = 'test-image';
  process.env.TINKER_API_KEY = 'test-key';
  process.env.ARTSY_TINKER_MODEL_PATH = 'tinker://test';
  records.set(key, { id, state: 'queued', owner: 'owner', createdAt: Date.now(), prompt: 'A fox' });
  await initialize(id);
  assert.equal(creations.length, 2);
  const renderConfig = creations.find(c => c.name.includes('render'));
  assert.equal(renderConfig.networkPolicy, 'deny-all');
  assert.equal(renderConfig.env, undefined);
  const agent = boxes.get(`artsy-agent-${id}`), renderer = boxes.get(`artsy-render-${id}`);
  assert.equal(agent.lastCommand.env.TINKER_API_KEY, 'test-key');
  assert.equal(renderer.lastCommand, undefined);
  assert.equal(records.get(key).state, 'running');

  const program = 'print("drawing")', png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aD1sAAAAASUVORK5CYII=', 'base64');
  data(agent, 'action.json', { id: 1, command: 'artsy-submit program.py' });
  data(renderer, 'result-1.json', { returncode: 0, content: [{ type: 'text', text: 'Submitted' }], terminal: true,
    submission: { source: program, png: png.toString('base64'), sourceHash: sha(program), imageHash: sha(png) } });
  assert.equal(await advance(id), false);
  assert.equal(renderer.lastCommand.env.TINKER_API_KEY, undefined);
  assert.equal(renderer.lastCommand.env.PYTHONPATH, '/opt/artsy/app:/opt/artsy/app/runtime');
  assert.equal(records.get(key).submitted, true);
  assert.deepEqual(records.get(key).artifacts.sort(), ['image.png', 'program.py']);
  assert.equal(events.at(-1), 'acknowledge');
  assert.equal(events.at(-2), 'persist');
  const reply = JSON.parse(agent.files.get('/vercel/sandbox/job/reply-1.json'));
  assert.equal(reply.submission, undefined);
  data(agent, 'done.json', { ok: true });
  assert.equal(await advance(id), true);
  await finalize(id);
  assert.equal(records.get(key).state, 'completed');
  await cleanup(id);
  assert.ok(agent.stopped && renderer.stopped);
});

test('cancellation wins over concurrent worker status updates and skips VM creation', async () => {
  records.set(key, { id, owner: 'owner', state: 'cancelled', createdAt: Date.now() });
  const count = creations.length;
  await initialize(id);
  await patch(id, { state: 'running' });
  assert.equal(records.get(key).state, 'cancelled');
  assert.equal(await advance(id), true);
  await finalize(id);
  assert.equal(creations.length, count);
  assert.equal(records.get(key).state, 'cancelled');
});

test('corrupt artifacts fail validation before they are recorded', async () => {
  records.set(key, { id, owner: 'owner', state: 'running', createdAt: Date.now(), agent: `artsy-agent-${id}`, renderer: `artsy-render-${id}` });
  const agent = boxes.get(`artsy-agent-${id}`), renderer = boxes.get(`artsy-render-${id}`);
  agent.files.delete('/vercel/sandbox/job/done.json');
  data(agent, 'action.json', { id: 2, command: 'artsy-submit program.py' });
  data(renderer, 'result-2.json', { returncode: 0, content: [], submission: { source: 'tampered', png: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aD1sAAAAASUVORK5CYII=', sourceHash: 'wrong', imageHash: 'wrong' } });
  await assert.rejects(advance(id), /Invalid submission/);
  assert.equal(records.get(key).submitted, undefined);
});

test('turn exhaustion retains editable source even without a valid image', async () => {
  records.set(key, { id, owner: 'owner', state: 'running', createdAt: Date.now(), agent: `artsy-agent-${id}`, renderer: `artsy-render-${id}` });
  const renderer = boxes.get(`artsy-render-${id}`);
  const source = '# partial drawing';
  data(renderer, 'snapshot.json', { source, sourceHash: sha(source) });
  await finalize(id);
  const value = records.get(key);
  assert.equal(value.state, 'completed');
  assert.equal(value.result.outcome, 'incomplete');
  assert.equal(value.result.turnLimitReached, true);
  assert.deepEqual(value.artifacts, ['program.py']);
});

test('cleanup attempts both VMs even if one stop fails', async () => {
  const agent = boxes.get(`artsy-agent-${id}`), renderer = boxes.get(`artsy-render-${id}`);
  renderer.stopped = false;
  const stop = agent.stop;
  agent.stop = async () => { throw new Error('Temporary failure'); };
  await assert.rejects(cleanup(id), /Temporary failure/);
  assert.equal(renderer.stopped, true);
  agent.stop = stop;
});


test('a prepared snapshot takes precedence over the optional registry image', async () => {
  records.set(key, { id, state: 'queued', owner: 'owner', createdAt: Date.now(), prompt: 'A circle' });
  process.env.ARTSY_SANDBOX_SNAPSHOT = 'snapshot-test';
  const count = creations.length;
  try {
    await initialize(id);
    for (const options of creations.slice(count)) {
      assert.deepEqual(options.source, { type: 'snapshot', snapshotId: 'snapshot-test' });
      assert.equal(options.image, undefined);
    }
  } finally {
    delete process.env.ARTSY_SANDBOX_SNAPSHOT;
  }
});

let dispatchDrawing;
mock.module('workflow/api', { namedExports: { start: (...args) => dispatchDrawing(...args) } });
const { HookConflictError, WorkflowRuntimeError, WorkflowStartError, WorkflowWorldError } = await import('workflow/errors');
const routeOwner = 'test-owner';
const hooks = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === '@/lib/server/session') {
      return nextResolve(`data:text/javascript,export const session = async () => '${routeOwner}'`, context);
    }
    if (specifier.startsWith('@/')) {
      return nextResolve(new URL(`../../${specifier.slice(2)}.ts`, import.meta.url).href, context);
    }
    if (specifier === './steps' && context.parentURL?.endsWith('/workflows/drawing.ts')) {
      return nextResolve('./steps.ts', context);
    }
    return nextResolve(specifier, context);
  },
});
const { GET, POST } = await import('../../app/api/[...path]/route.ts');
hooks.deregister();
const active = `artsy:active:${routeOwner}`;
const context = (...path) => ({ params: Promise.resolve({ path }) });
const submit = (requestId, prompt = 'A fox') => POST(new Request('https://artsy.example/api/artsy/runs', {
  method: 'POST', headers: { 'Idempotency-Key': requestId }, body: JSON.stringify({ prompt }),
}), context('artsy', 'runs'));
const poll = id => GET(new Request(`https://artsy.example/api/runs/${id}`), context('runs', id));

test('an accepted start with a lost reply keeps the queued job and retries using its original token', async () => {
  const started = [];
  dispatchDrawing = async (_draw, [id, owner], { experimental_hook: hook }) => {
    assert.equal(owner, routeOwner);
    started.push(hook.token);
    if (started.length === 1) throw new WorkflowStartError('wrun_first', 'admission', new Error('Reply lost'));
    assert.equal(await claim(id, routeOwner, 'wrun_first'), true);
    throw new HookConflictError(hook.token, 'wrun_first', { kind: 'start' });
  };
  const requestId = 'b'.repeat(32);
  const response = await submit(requestId);
  assert.equal(response.status, 202);
  const { id } = await response.json();
  assert.equal(records.get(`artsy:job:${id}`).state, 'queued');
  assert.equal(locks.get(active), id);
  assert.equal((await submit('c'.repeat(32), 'A different drawing')).status, 409);
  assert.equal((await poll(id)).status, 200);
  assert.equal(started.length, 1);
  now += 16000;
  assert.equal((await poll(id)).status, 200);
  assert.deepEqual(started, [`artsy-drawing:${id}`, `artsy-drawing:${id}`]);
  assert.equal(await claim(id, routeOwner, 'wrun_second'), false);
  await patch(id, { state: 'completed' });
  await cleanup(id);
  assert.deepEqual(await (await submit(requestId)).json(), { id });
  assert.equal((await submit(requestId, 'A different drawing')).status, 409);
  assert.equal(started.length, 2);
});

test('a retry recovers a lost reservation reply and the worker retries recording ownership', async () => {
  let starts = 0;
  dispatchDrawing = async () => {
    starts++;
    // HTTP acknowledgement needs no job update after Workflow returns.
    return { get runId() { assert.fail('The route must not read or persist the run ID'); } };
  };
  const requestId = 'd'.repeat(32);
  try {
    failReservation = 'before';
    assert.equal((await submit(requestId, '123')).status, 503);
    assert.equal(locks.has(active), false);
    failReservation = 'after';
    assert.equal((await submit(requestId, '123')).status, 503);
    assert.equal(starts, 0);
    assert.ok(locks.has(active));
  } finally {
    failReservation = undefined;
  }
  const response = await submit(requestId, '123');
  assert.equal(response.status, 202);
  const { id } = await response.json();
  assert.equal(locks.get(active), id);
  assert.equal(starts, 1);
  failClaim = true;
  try {
    await assert.rejects(claim(id, routeOwner, 'wrun_recorded'), /Redis unavailable/);
  } finally {
    failClaim = false;
  }
  assert.equal(await claim(id, routeOwner, 'wrun_recorded'), true);
  assert.equal(await claim(id, routeOwner, 'wrun_recorded'), true);
  assert.equal(records.get(`artsy:job:${id}`).runId, 'wrun_recorded');
  await cleanup(id);
});

test('polling starts the existing drawing when the first start was never admitted', async () => {
  let starts = 0;
  dispatchDrawing = async (_draw, [id, owner]) => {
    if (++starts === 1) throw new WorkflowStartError('wrun_lost', 'queue', new Error('Unavailable'));
    assert.equal(await claim(id, owner, 'wrun_recovered'), true);
    return { runId: 'wrun_recovered' };
  };
  const response = await submit('a'.repeat(32));
  assert.equal(response.status, 202);
  const { id } = await response.json();
  now += 16000;
  assert.equal((await poll(id)).status, 200);
  assert.equal(starts, 2);
  assert.equal(records.get(`artsy:job:${id}`).runId, 'wrun_recovered');
  await cleanup(id);
});

test('a World that refuses start hooks can retry through ordinary starts with a single drawing claim', async () => {
  let hooked = 0;
  const ordinary = [];
  dispatchDrawing = async (_draw, [id, owner], options) => {
    if (options) {
      hooked++;
      throw new WorkflowWorldError('start({ experimental_hook }) requires a World that supports atomic start Hooks, and the configured World does not. No run was created.', {
        code: 'WORLD_CONTRACT_ERROR',
      });
    }
    ordinary.push(id);
    if (ordinary.length === 1) throw new Error('Ordinary start reply lost');
    assert.equal(await claim(id, owner, 'wrun_second'), true);
    assert.equal(await claim(id, owner, 'wrun_first'), false);
    return { runId: 'wrun_second' };
  };
  const response = await submit('1'.repeat(32));
  assert.equal(response.status, 202);
  const { id } = await response.json();
  assert.equal(locks.get(active), id);
  now += 16000;
  assert.equal((await poll(id)).status, 200);
  assert.equal(hooked, 2);
  assert.deepEqual(ordinary, [id, id]);
  assert.equal(records.get(`artsy:job:${id}`).runId, 'wrun_second');
  await cleanup(id);
});

test('a contract error from an already queued run does not trigger an ordinary start', async () => {
  dispatchDrawing = async (_draw, _args, options) => {
    assert.ok(options);
    throw new WorkflowWorldError('The run was created, but the World did not confirm reserving its start Hook token. The run is queued and may execute.', {
      code: 'WORLD_CONTRACT_ERROR',
    });
  };
  const response = await submit('2'.repeat(32));
  assert.equal(response.status, 202);
  const { id } = await response.json();
  assert.equal(locks.get(active), id);
  assert.equal(records.get(`artsy:job:${id}`).state, 'queued');
  await cleanup(id);
});

test('a definitive pre-start rejection releases only the original lock', async () => {
  const successor = 'e'.repeat(32);
  dispatchDrawing = async () => {
    locks.set(active, successor);
    throw new WorkflowRuntimeError("'start' received an invalid workflow function.");
  };
  const response = await submit('f'.repeat(32));
  assert.equal(response.status, 202);
  const { id } = await response.json();
  assert.equal((await (await poll(id)).json()).state, 'failed');
  assert.equal(await claim(id, routeOwner, 'wrun_late'), false);
  await cleanup(id);
  assert.equal(locks.get(active), successor);
});
