const {test}=require('node:test');
const assert=require('node:assert/strict');
const vm=require('node:vm');
const fs=require('node:fs');
const source=fs.readFileSync(__dirname+'/../../voiceweb/audio-worklet.js','utf8');

function capture(rate, block, frameMS, frameBytes=6400) {
  const messages=[];let Processor;
  vm.runInNewContext(source,{sampleRate:rate,ArrayBuffer,DataView,
    AudioWorkletProcessor:class {port={postMessage:(data,transfer)=>{
      if(data instanceof ArrayBuffer)assert.deepEqual(Array.from(transfer),[data]);
      messages.push(structuredClone(data,{transfer}));
    }};},
    registerProcessor:(_,value)=>{Processor=value;}});
  const processor=new Processor({processorOptions:{frameMS}});
  const count=rate+Math.round(rate*.017);
  const samples=Float32Array.from({length:count},(_,i)=>Math.sin(i*.041)*.8);
  for(let i=0;i<count;i+=block)processor.process([[samples.subarray(i,i+block)]]);
  processor.port.onmessage({data:'stop'});
  assert.equal(messages.pop(),'stopped');
  const flushed=messages.length;
  processor.port.onmessage({data:'stop'});
  assert.equal(messages.length,flushed);
  assert.equal(processor.process([[samples]]),false);
  const pcm=messages.filter(message=>message instanceof ArrayBuffer);
  const levels=messages.filter(message=>!(message instanceof ArrayBuffer));
  assert.ok(levels.length>0);
  assert.ok(levels.every(message=>Number.isFinite(message.level)&&message.level>=0&&message.level<=1));
  assert.ok(pcm.slice(0,-1).every(buffer=>buffer.byteLength===frameBytes));
  assert.equal(pcm.at(-1).byteLength,(Math.floor(count*16000/rate)*2)%frameBytes||frameBytes);
  return Buffer.concat(pcm.map(buffer=>Buffer.from(buffer)));
}
for(const rate of [16000,44100,48000])test(`worklet ${rate} Hz preserves sample count and phase across render quanta`,()=>{
  const want=capture(rate,128);
  assert.equal(want.byteLength,Math.floor((rate+Math.round(rate*.017))*16000/rate)*2);
  for(const size of [1,127,256,4096])assert.deepEqual(capture(rate,size),want);
});

test('short capture frames preserve the resampled PCM through the final transfer',()=>{
  const want=capture(44100,128);
  for(const ms of [20,40,100,200])assert.deepEqual(capture(44100,127,ms,ms*32),want);
  for(const ms of [0,19,201,40.5,'40'])assert.deepEqual(capture(44100,127,ms),want);
});
