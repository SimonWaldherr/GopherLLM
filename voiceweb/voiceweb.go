// Package voiceweb embeds an AudioWorkletProcessor that resamples microphone
// audio to 16 kHz mono PCM16 and sends blocks to the page via postMessage.
//
// Each application wires these events to its own controls and endpoints.
// See server/web_ui/audio.js for the GopherLLM chat client.
package voiceweb

import _ "embed"

// AudioWorkletJS is the source of the "voxtral-pcm" AudioWorkletProcessor.
// After registering it via AudioContext.audioWorklet.addModule, a caller can
// set processorOptions.frameMS on its AudioWorkletNode to a whole duration
// from 20 to 200 milliseconds. The default is 200 milliseconds. The node
// posts PCM16 ArrayBuffer chunks over MessagePort. Send "stop" to flush the
// final partial block, if any, followed by the string "stopped".
//
//go:embed audio-worklet.js
var AudioWorkletJS string
