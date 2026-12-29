# Hestia Satellite 0.3.0

A native iOS 16+ and iPadOS 16+ client. Only the Mac runs GopherLLM. The Apple targets share [microphone capture, keyword spotting and speech output](../HestiaMac/HestiaMac/Microphone.swift). No package downloads or model files are required on the satellite.

## First connection

1. [Build Hestia for macOS](../HestiaMac/README.md). For voice, import a local Whisper, Phonon or Voxtral model in Settings. Text commands work immediately.
2. On the Mac, open Home (Zuhause), enable satellites, name the iPad, assign **Küche** for the demo, choose a language and decide whether to permit control. Approve access to generate a single-use two-minute invitation. Anyone with that invitation can redeem the grant first. Keep it private.
3. Open `HestiaSatellite.xcodeproj` in Xcode. For physical hardware select your signing team and device. Install and launch the app. Apple signing is separate from using Hestia. The assistant has no account or internet requirement.
4. In the gear menu, select the Bonjour host or enter its DNS name or IPv4 address without a port. Scan the Mac’s QR code on supported devices or paste the entire code. Tap Pair. Refresh the Mac peer list and check the new entry. Revoke and issue a new invitation to change the room or permissions.
5. Try “turn on the light”, “Mach’s a bisserl dunkler”, “Und im Flur auch” after a power command, or “Wie warm ist es bei uns im Wohnzimmer?” Tap the microphone to start recording. Audio streams to the Mac immediately. Tap again to finish or wait for the 30-second limit. Stop cancels the turn and asks the Mac to discard the unfinished clip. The optional partial transcript costs extra inference and cannot trigger actions.

The room is a default for resolving commands. Every paired satellite sees the shared inventory across rooms. Control is a separate permission. Sensitive devices require local confirmation and cannot be operated by a satellite. Documents, internet searches, pairing administration and the development API are unavailable through the satellite listener.

## Local activation

Push-to-talk is the default. For hands-free use, choose a phrase and either record it three times in Settings or import a compatible Core ML classifier. Enrollment is experimental. It compares normalized frequency bands with dynamic time warping, keeps only features in memory, and expires when the app exits. Test with your normal background noise. Local classification can miss a phrase or falsely activate. Voice is never an identity check.

A Core ML `.mlmodel` must take a float32 `audio` vector of 16,000 normalized mono samples and emit a double `probability` for the chosen phrase. The classifier scans overlapping windows at the start of a segmented utterance. Imported models take precedence over enrollment. A microWakeWord TFLite file expects its own streaming feature pipeline and interpreter and cannot be imported directly.

Say “Hey Hestia” and the command together. Hands-free mode keeps pre-roll and checks activation locally before sending a clip. The Mac checks the leading phrase again. During the configurable follow-up window speech can be transmitted without activation. Set it to zero to require activation every time. The foreground mode keeps the screen awake. Background capture requires a separate opt-in and an active recording session. Interruptions stop capture. Start listening again after an interruption or disconnect.

## Transport and storage

The Mac advertises `_hestia._tcp` on port 8788. Discovery provides only an address. The invitation includes a SHA-256 leaf certificate pin and a random one-time secret. The client uses TLS 1.3, rejects redirects, and stores the resulting bearer credential and pin in the device-only Keychain. The Mac stores a private key, certificate and hashed grants in its application support directory. Protect that directory. Keep the listener on a trusted LAN and do not forward its port.

The POST routes below `/v1/` accept a bearer credential. A `begin` response supplies an opaque clip ID for `chunk` and `finish` in `X-Clip`. The current media type is `audio/pcm;rate=16000;channels=1;format=s16le`. The server discards unfinished buffers after 35 seconds. `cancel` stops work for the current peer. After a disconnect, the app clears the previous reply and its controls. It polls for the host every 20 seconds in the foreground. Lost acknowledgments are never retried automatically. Check state before repeating an uncertain action. The first hands-free activation reserves a two-second window across satellites, so simultaneous independent requests can also be suppressed.

## Verification

Run the following from the repository root on a Mac with Xcode and an installed iOS simulator SDK.

```sh
xcodebuild -project apps/HestiaSatellite/HestiaSatellite.xcodeproj \
  -scheme HestiaSatellite -sdk iphonesimulator \
  -destination 'generic/platform=iOS Simulator' build
(cd cmd/hestia && go test -race ./... && go vet ./... && node --test frontend.test.cjs)
```

Use a signed simulator build for Keychain tests. Before deployment, verify real microphone capture, distance and false wakes, installed voices, Wi-Fi loss during a command, background interruptions, revocation, and physical feedback with your own devices.
