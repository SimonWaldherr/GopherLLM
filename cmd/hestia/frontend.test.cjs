const assert = require('node:assert/strict');
const test = require('node:test');
const gate = import('./internal/hestia/web/listen-audio.mjs');

function pcm(ms, amplitude = 0, offset = 0) {
  const frame = new ArrayBuffer(ms * 32);
  const samples = new DataView(frame);
  for (let i = 0; i < frame.byteLength / 2; i++) {
    samples.setInt16(i * 2, offset + (i % 32 < 16 ? amplitude : -amplitude), true);
  }
  return frame;
}

function push(gate, ms, amplitude, step = 40, offset = 0) {
  const events = [];
  for (let start = 0; start < ms; start += step) {
    const event = gate.push(pcm(Math.min(step, ms - start), amplitude, offset));
    if (event) events.push(event);
  }
  return events;
}

test('listen rejects a click and DC offset, then keeps a quiet onset and an internal pause', async () => {
  const {ListenAudio} = await gate;
  const audio = new ListenAudio();
  assert.deepEqual(push(audio, 480, 55, 40, 800), []);
  assert.deepEqual(push(audio, 40, 1700), []);
  assert.deepEqual(push(audio, 640, 55, 40, 800), []);
  assert.deepEqual(push(audio, 120, 110), []); // An onset below the gate threshold.
  assert.deepEqual(push(audio, 160, 240), []);
  assert.deepEqual(push(audio, 400, 55), []);
  assert.deepEqual(push(audio, 240, 280), []);
  assert.deepEqual(push(audio, 480, 55), []);
  const [utterance] = push(audio, 40, 55);
  assert.equal(utterance.kind, 'clip');
  assert.equal(utterance.start, 1280);
  assert.equal(utterance.end, 2080);
  assert.equal(utterance.pcm.byteLength, (240 + 800 + 520) * 32);
  const prefix = new DataView(utterance.pcm.buffer);
  assert.equal(prefix.getInt16(120 * 32, true), 110);
});

test('listen timing follows elapsed samples and drops an oversized utterance until quiet', async () => {
  const {ListenAudio, maxListenMS} = await gate;
  for (const step of [20, 40, 80]) {
    const audio = new ListenAudio();
    assert.deepEqual(push(audio, 160, 650, step), []);
    assert.deepEqual(push(audio, 500, 0, step), []);
    const [utterance] = push(audio, 20, 0, step);
    assert.equal(utterance.pcm.byteLength, (160 + 520) * 32);
  }
  const audio = new ListenAudio();
  assert.deepEqual(push(audio, maxListenMS + 40, 650), [{kind: 'tooLong'}]);
  assert.deepEqual(push(audio, 160, 650), []);
  assert.deepEqual(push(audio, 520, 0), [{kind: 'ready'}]);
  assert.equal(push(audio, 160, 650).length, 0);
  assert.equal(push(audio, 520, 0)[0].kind, 'clip');
});

test('silence across the clip limit counts toward the next utterance', async () => {
  const {ListenAudio, maxListenMS} = await gate;
  const audio = new ListenAudio();
  push(audio, maxListenMS - 400, 650);
  assert.deepEqual(push(audio, 520, 0), [{kind: 'tooLong'}, {kind: 'ready'}]);
  push(audio, 160, 650);
  assert.equal(push(audio, 520, 0)[0].kind, 'clip');
});

test('a steady moderate background present at startup cannot leave listen mode stuck', async () => {
  const {ListenAudio, maxListenMS} = await gate;
  const audio = new ListenAudio();
  assert.deepEqual(push(audio, maxListenMS + 40, 260), [{kind: 'tooLong'}]);
  assert.deepEqual(push(audio, 1200, 260), [{kind: 'ready'}]);
  assert.deepEqual(push(audio, 1000, 260), []);
  assert.deepEqual(push(audio, 200, 980), []);
  assert.equal(push(audio, 520, 260)[0].kind, 'clip');
});

test('the next utterance can reuse verified wake audio within a bounded interval', async () => {
  const {canFollowWake, wakeFollowupPCM, followupMS, maxListenMS} = await gate;
  const wake = {end: 1200, pcm: Uint8Array.of(1, 2)};
  const candidate = {start: 1800, pcm: Uint8Array.of(3, 4)};
  assert.deepEqual(wakeFollowupPCM(wake, candidate), Uint8Array.of(1, 2, 3, 4));
  assert.equal(wakeFollowupPCM(null, candidate), candidate.pcm);
  for (const start of [1100, wake.end + followupMS + 1]) {
    assert.equal(canFollowWake(wake, start), false);
    assert.equal(wakeFollowupPCM(wake, {...candidate, start}), candidate.pcm);
  }
  const limit = new Uint8Array(maxListenMS * 32);
  assert.equal(wakeFollowupPCM(wake, {...candidate, pcm: limit}), limit);
});
