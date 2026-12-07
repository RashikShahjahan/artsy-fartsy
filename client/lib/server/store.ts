import { Redis } from '@upstash/redis';
import type { Run } from '../types';
export type Job = Run & { owner: string; createdAt: number; runId?: string; dispatchAfter?: number; agent?: string; renderer?: string; commandId?: string; action?: number; submitted?: boolean; files?: Record<string, string> };
export function redis() {
  if (process.env.KV_REST_API_URL && process.env.KV_REST_API_TOKEN && !process.env.UPSTASH_REDIS_REST_URL) {
    return new Redis({ url: process.env.KV_REST_API_URL, token: process.env.KV_REST_API_TOKEN });
  }
  return Redis.fromEnv();
}
const key = (id: string) => `artsy:job:${id}`;
const activeKey = (owner: string) => `artsy:active:${owner}`;
const activeSeconds = 1200;
const fields = (value: Partial<Job>) => Object.entries(value)
  .filter(([, field]) => field !== undefined)
  .flatMap(([name, field]) => [name, typeof field === 'string' && name !== 'prompt' ? field : JSON.stringify(field)]);
export async function job(id: string) { return redis().hgetall<Job>(key(id)); }
export async function patch(id: string, value: Partial<Job>) {
  // Cancellation wins even when a worker finishes concurrently.
  await redis().eval(`
    local cancelled = redis.call('HGET', KEYS[1], 'state') == 'cancelled'
    for i = 1, #ARGV, 2 do
      if ARGV[i] ~= 'state' or not cancelled then
        redis.call('HSET', KEYS[1], ARGV[i], ARGV[i + 1])
      end
    end
    return 1
  `, [key(id)], fields(value));
}
export async function reserve(value: Job) {
  // A caller can safely retry if it loses the reply to this atomic reservation.
  return await redis().eval<unknown[], number>(`
    if redis.call('EXISTS', KEYS[1]) == 1 then return 2 end
    if redis.call('EXISTS', KEYS[2]) == 1 then return 0 end
    redis.call('ZADD', KEYS[3], ARGV[2], ARGV[1])
    redis.call('HSET', KEYS[1], unpack(ARGV, 4))
    redis.call('SET', KEYS[2], ARGV[1], 'EX', ARGV[3])
    return 1
  `, [key(value.id), activeKey(value.owner), `artsy:history:${value.owner}`],
  [value.id, value.createdAt, activeSeconds, ...fields({ ...value, dispatchAfter: 0 })]);
}
export async function beginDispatch(value: Job) {
  // Older jobs have no dispatchAfter field and may already have a workflow in flight.
  if (value.state !== 'queued' || value.dispatchAfter === undefined) return false;
  return await redis().eval<unknown[], number>(`
    local after = redis.call('HGET', KEYS[1], 'dispatchAfter')
    if not after or redis.call('HGET', KEYS[1], 'state') ~= 'queued' then return 0 end
    if redis.call('GET', KEYS[2]) ~= ARGV[1] then
      redis.call('HSET', KEYS[1], 'state', 'failed')
      return 0
    end
    if redis.call('HEXISTS', KEYS[1], 'runId') == 1 then return 0 end
    local time = redis.call('TIME')
    local now = tonumber(time[1]) * 1000 + math.floor(tonumber(time[2]) / 1000)
    if tonumber(after) > now then return 0 end
    redis.call('HSET', KEYS[1], 'dispatchAfter', now + 15000)
    return 1
  `, [key(value.id), activeKey(value.owner)], [value.id]) === 1;
}
export async function claimDrawing(id: string, owner: string, runId: string) {
  // An admitted run must own the drawing before it can start any paid work.
  return await redis().eval<unknown[], number>(`
    if redis.call('HGET', KEYS[1], 'state') ~= 'queued'
      or redis.call('HGET', KEYS[1], 'owner') ~= ARGV[2]
      or redis.call('GET', KEYS[2]) ~= ARGV[1] then return 0 end
    local runId = redis.call('HGET', KEYS[1], 'runId')
    if runId and runId ~= ARGV[3] then return 0 end
    redis.call('HSET', KEYS[1], 'runId', ARGV[3])
    redis.call('EXPIRE', KEYS[2], ARGV[4])
    return 1
  `, [key(id), activeKey(owner)], [id, owner, runId, activeSeconds]) === 1;
}
export async function failDispatch(value: Job) {
  await redis().eval(`
    if redis.call('HGET', KEYS[1], 'state') == 'queued'
      and redis.call('HEXISTS', KEYS[1], 'runId') == 0 then
      redis.call('HSET', KEYS[1], 'state', 'failed')
      if redis.call('GET', KEYS[2]) == ARGV[1] then return redis.call('DEL', KEYS[2]) end
    end
    return 0
  `, [key(value.id), activeKey(value.owner)], [value.id]);
}
export async function releaseDrawing(owner: string, id: string) {
  await redis().eval(
    "if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end return 0",
    [activeKey(owner)], [id]);
}
export async function history(owner: string) {
  const ids = await redis().zrange<string[]>(`artsy:history:${owner}`, 0, 99, { rev: true });
  return (await Promise.all(ids.map(job))).filter((j): j is Job => !!j);
}
export function publicJob(value: Job): Run {
  const { id, state, prompt, parent_id, artifacts, progress, result } = value;
  return { id, state, prompt, parent_id, artifacts, progress, result };
}
