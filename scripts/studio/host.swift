// The sound of the studio page (docs/STUDIO.md): holds the instruments (Serum, or a SoundFont), shows a plug-in's own window, and
// carries MIDI between the page, a keyboard and live_solo.py. One JSON object a line on stdin, answers and events on stdout; it
// ends when stdin does. A browser cannot open an Audio Unit, so this program does.
//
//   keys in:   "keys" commands from the page, and the chosen MIDI keyboard
//   while live ("live" command): keys go to the virtual source "web keys", which live_solo.py plays from; it answers on
//              "live solo out" (solo) and "live solo left" (the left hand, HOLD ms late), and those sound here
//   else:      keys sound here at once
import AppKit
import AudioToolbox
import AVFoundation
import CoreMIDI

func code(_ s: String) -> OSType { s.utf8.reduce(0) { $0 << 8 | OSType($1) } }

let outLock = NSLock()
func say(_ x: [String: Any]) {
    autoreleasepool {                                                             // CoreMIDI's thread and the one reading stdin never empty their own: 9 KB a note stayed
        guard let d = try? JSONSerialization.data(withJSONObject: x) else { return }
        outLock.lock(); defer { outLock.unlock() }
        FileHandle.standardOutput.write(d + Data([10]))
    }
}

struct Failure: Error { let text: String }

// ---------- plug-ins

/// Registers the instruments of an Audio Unit bundle for this process. macOS keeps a list of its own, but it can be out of date:
/// on the machine this was written on it named Apple's units only, with Serum installed.
func register(_ path: String) throws -> AudioComponentDescription {
    guard let info = NSDictionary(contentsOfFile: path + "/Contents/Info.plist"), let list = info["AudioComponents"] as? [[String: Any]],
          let c = list.first(where: { $0["type"] as? String == "aumu" }), let sub = c["subtype"] as? String, let maker = c["manufacturer"] as? String,
          let start = c["factoryFunction"] as? String
    else { throw Failure(text: "악기 플러그인이 아님: \(path)") }
    var d = AudioComponentDescription(componentType: code("aumu"), componentSubType: code(sub), componentManufacturer: code(maker), componentFlags: 0, componentFlagsMask: 0)
    if AudioComponentFindNext(nil, &d) != nil { return d }
    guard let b = CFBundleCreate(nil, URL(fileURLWithPath: path) as CFURL) else { throw Failure(text: "플러그인을 찾지 못함: \(path)") }
    var why: Unmanaged<CFError>?
    guard CFBundleLoadExecutableAndReturnError(b, &why) else { throw Failure(text: "플러그인을 불러오지 못함: \(why.map { "\($0.takeRetainedValue())" } ?? path)") }
    guard let f = CFBundleGetFunctionPointerForName(b, start as CFString) else { throw Failure(text: "플러그인의 시작 함수가 없음: \(path)") }
    AudioComponentRegister(&d, (c["name"] as? String ?? path) as CFString, 1, unsafeBitCast(f, to: AudioComponentFactoryFunction.self))
    return d
}

/// One hand: an instrument, its volume, and which notes are down.
final class Part {
    let name: String, mixer = AVAudioMixerNode()
    var unit: AVAudioUnit?, window: NSWindow?, kind = "", down = Set<UInt8>(), peak: Float = 0
    let lock = NSLock()
    init(_ name: String) { self.name = name }

    func midi(_ a: UInt8, _ b: UInt8, _ c: UInt8) {
        lock.lock(); defer { lock.unlock() }
        guard let u = unit else { return }
        let on = a & 0xF0 == 0x90 && c > 0
        if on { down.insert(b) } else if a & 0xE0 == 0x80 { down.remove(b) }
        MusicDeviceMIDIEvent(u.audioUnit, UInt32(on ? 0x90 : a & 0xF0 == 0x90 ? 0x80 : a & 0xF0), UInt32(b), UInt32(c), 0)
    }

    func quiet() {
        lock.lock(); defer { lock.unlock() }
        guard let u = unit else { return }
        for p in down { MusicDeviceMIDIEvent(u.audioUnit, 0x80, UInt32(p), 0, 0); tell(name, 0x80, p, 0) }
        down = []
        MusicDeviceMIDIEvent(u.audioUnit, 0xB0, 64, 0, 0)
        MusicDeviceMIDIEvent(u.audioUnit, 0xB0, 123, 0, 0)
    }
}

let engine = AVAudioEngine()
let parts = ["solo": Part("solo"), "left": Part("left")]
let format = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2)!
let muted = ProcessInfo.processInfo.environment["STUDIO_MUTE"] == "1"        // tests: everything runs, nothing is heard

func part(_ m: [String: Any]) throws -> Part {
    guard let p = parts[m["part"] as? String ?? ""] else { throw Failure(text: "part는 solo나 left") }
    return p
}

/// Puts an instrument into a part. `kind` is the path of an Audio Unit bundle, or of a SoundFont with a program number.
func load(_ p: Part, _ kind: String, _ program: Int, _ done: @escaping (Error?) -> Void) {
    p.quiet()
    p.window?.close()
    func put(_ u: AVAudioUnit) {
        let old = p.unit
        p.lock.lock(); p.unit = nil; p.lock.unlock()
        if let o = old { o.removeTap(onBus: 0); engine.disconnectNodeOutput(o); engine.detach(o) }
        engine.attach(u)
        engine.connect(u, to: p.mixer, format: format)
        u.installTap(onBus: 0, bufferSize: 2048, format: nil) { b, _ in         // before the volume: what the instrument gives
            guard let x = b.floatChannelData else { return }
            var top: Float = 0
            for i in 0..<Int(b.frameLength) { top = max(top, abs(x[0][i])) }
            p.peak = max(p.peak, top)
        }
        p.lock.lock(); p.unit = u; p.kind = kind; p.down = []; p.lock.unlock()
    }
    if kind.hasSuffix(".sf2") {
        guard FileManager.default.isReadableFile(atPath: kind) else { return done(Failure(text: "음색 파일이 없음: \(kind)")) }      // an empty sampler would beep
        let u = AVAudioUnitSampler()
        put(u)
        do {
            try u.loadSoundBankInstrument(at: URL(fileURLWithPath: kind), program: UInt8(program), bankMSB: UInt8(kAUSampler_DefaultMelodicBankMSB), bankLSB: 0)
            done(nil)
        } catch { done(error) }
        return
    }
    do {
        AVAudioUnit.instantiate(with: try register(kind), options: []) { u, e in
            DispatchQueue.main.async {
                guard let u = u else { return done(e ?? Failure(text: "플러그인이 켜지지 않음")) }
                put(u)
                done(nil)
            }
        }
    } catch { done(error) }
}

func start() throws {
    if engine.isRunning { return }
    if let a = engine.outputNode.audioUnit {                                      // 128 frames: a note waits at most 3 ms. For this program only
        var n = UInt32(128)
        AudioUnitSetProperty(a, kAudioDevicePropertyBufferFrameSize, kAudioUnitScope_Global, 0, &n, 4)
    }
    engine.mainMixerNode.outputVolume = muted ? 0 : 1
    engine.prepare()
    try engine.start()
}

// ---------- notes into a file (docs/DJ_SOLO.md)

/// Plays each of `jobs` through an instrument of its own into a WAV file, without the sound card: the player's sound goes on meanwhile.
/// A job is {"out": path, "seconds": length, "notes": [[start, length, pitch, velocity], ...], "sets": [[time, knob, 0..1], ...], "sound": a
/// sound for this one and those after it}, times in seconds.
/// The engine is asked for exactly the frames up to the next event, so every note begins on its own sample.
func render(_ m: [String: Any], _ done: @escaping (Error?, [String: Any]) -> Void) {
    let rate = m["rate"] as? Double ?? 44100, kind = m["path"] as? String ?? "", p = Part("file"), e = AVAudioEngine()
    let f = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!
    func go(_ u: AVAudioUnit) throws {
        try e.enableManualRenderingMode(.offline, format: f, maximumFrameCount: 512)
        e.attach(u)
        e.connect(u, to: e.mainMixerNode, format: f)
        p.unit = u
        if kind.hasSuffix(".sf2") {
            try (u as! AVAudioUnitSampler).loadSoundBankInstrument(at: URL(fileURLWithPath: kind), program: UInt8(m["program"] as? Int ?? 0), bankMSB: UInt8(kAUSampler_DefaultMelodicBankMSB), bankLSB: 0)
        }
        if let x = m["sound"] as? String { try loadSound(p, x) }
        try e.start(); defer { e.stop() }
        let b = AVAudioPCMBuffer(pcmFormat: f, frameCapacity: 512)!, knobs = u.auAudioUnit.parameterTree?.allParameters ?? []
        func run(_ frames: Int, _ to: AVAudioFile?, _ skip: inout Int) throws {
            var left = frames
            while left > 0 {
                switch try e.renderOffline(AVAudioFrameCount(min(512, left)), to: b) {
                case .success:
                    left -= Int(b.frameLength)
                    if skip >= Int(b.frameLength) { skip -= Int(b.frameLength); continue }
                    if skip > 0, let x = b.floatChannelData {
                        let n = Int(b.frameLength) - skip
                        for c in 0..<2 { memmove(x[c], x[c] + skip, n * 4) }
                        b.frameLength = AVAudioFrameCount(n); skip = 0
                    }
                    try to?.write(from: b)
                case .cannotDoInCurrentContext: usleep(500)
                default: throw Failure(text: "소리를 파일로 만들다가 멈춤")
                }
            }
        }
        let late = Int(u.auAudioUnit.latency * rate)
        for j in m["jobs"] as? [[String: Any]] ?? [] {
            if let x = j["sound"] as? String { try loadSound(p, x) }
            var todo: [(Int, Int, () -> Void)] = []                               // frame, order within it, what to do
            for n in j["notes"] as? [[Double]] ?? [] where n.count == 4 {
                let a = Int((n[0] * rate).rounded()), z = max(a + 1, Int(((n[0] + n[1]) * rate).rounded())), q = UInt8(n[2]), v = UInt8(max(1, min(127, n[3])))
                todo.append((a, 2, { p.midi(0x90, q, v) }))
                todo.append((z, 1, { p.midi(0x80, q, 0) }))
            }
            for x in j["sets"] as? [[Any]] ?? [] where x.count == 3 {
                guard let t = x[0] as? Double, let v = x[2] as? Double, let k = knobs.first(where: { $0.displayName == x[1] as? String }) else { throw Failure(text: "없는 조절값: \(x)") }
                todo.append((Int(t * rate), 0, { AudioUnitSetParameter(u.audioUnit, AudioUnitParameterID(truncatingIfNeeded: k.address), kAudioUnitScope_Global, 0, k.minValue + (k.maxValue - k.minValue) * Float(v), 0) }))
            }
            let total = Int((j["seconds"] as? Double ?? 0) * rate) + late
            let out = try AVAudioFile(forWriting: URL(fileURLWithPath: j["out"] as? String ?? ""), settings: f.settings)
            var now = 0, skip = late, none = 0
            for (at, _, what) in todo.sorted(by: { ($0.0, $0.1) < ($1.0, $1.1) }) where at < total {
                if at > now { try run(at - now, out, &skip); now = at }
                what()
            }
            try run(total - now, out, &skip)
            for q in p.down { p.midi(0x80, q, 0) }
            p.midi(0xB0, 123, 0)
            try run(Int(3 * rate), nil, &none)                                    // the next file begins in silence
        }
    }
    func about(_ u: AVAudioUnit) -> [String: Any] {                               // the knobs as the last sound has them, 0..1
        let all = u.auAudioUnit.parameterTree?.allParameters ?? []
        return ["latency": u.auAudioUnit.latency * 1000, "knobs": m["knobs"] as? Bool == true ? values(p, all.map { $0.displayName }) : []]
    }
    func begin(_ u: AVAudioUnit) { DispatchQueue.global().async { do { try go(u); done(nil, about(u)) } catch { done(error, [:]) }; e.detach(u) } }
    if kind.hasSuffix(".sf2") {
        guard FileManager.default.isReadableFile(atPath: kind) else { return done(Failure(text: "음색 파일이 없음: \(kind)"), [:]) }
        return begin(AVAudioUnitSampler())
    }
    do {
        AVAudioUnit.instantiate(with: try register(kind), options: []) { u, x in
            DispatchQueue.main.async { if let u = u { begin(u) } else { done(x ?? Failure(text: "플러그인이 켜지지 않음"), [:]) } }
        }
    } catch { done(error, [:]) }
}

// ---------- a plug-in's own window

/// AUCocoaUIBase of AudioToolbox/AUCocoaUIView.h, which Swift does not see.
@objc protocol PlugInView { @objc(uiViewForAudioUnit:withSize:) func view(_ unit: UnsafeMutableRawPointer, _ size: NSSize) -> NSView? }

func open(_ p: Part) throws {
    guard let u = p.unit, !p.kind.hasSuffix(".sf2") else { throw Failure(text: "이 악기에는 창이 없음") }
    if let w = p.window { NSApp.activate(ignoringOtherApps: true); w.makeKeyAndOrderFront(nil); return }
    var size = UInt32(0), can = DarwinBoolean(false)
    guard AudioUnitGetPropertyInfo(u.audioUnit, kAudioUnitProperty_CocoaUI, kAudioUnitScope_Global, 0, &size, &can) == noErr, size > 0 else { throw Failure(text: "플러그인에 창이 없음") }
    let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: 8); defer { raw.deallocate() }
    guard AudioUnitGetProperty(u.audioUnit, kAudioUnitProperty_CocoaUI, kAudioUnitScope_Global, 0, raw, &size) == noErr else { throw Failure(text: "플러그인 창의 정보를 읽지 못함") }
    let i = raw.assumingMemoryBound(to: AudioUnitCocoaViewInfo.self).pointee
    let url = i.mCocoaAUViewBundleLocation.takeRetainedValue() as URL, name = i.mCocoaAUViewClass.takeRetainedValue() as String
    guard let b = Bundle(url: url), b.load(), let c = b.classNamed(name) as? NSObject.Type, case let made = c.init(),
          made.responds(to: #selector(PlugInView.view(_:_:))),
          let v = unsafeBitCast(made, to: PlugInView.self).view(UnsafeMutableRawPointer(u.audioUnit), NSSize(width: 1000, height: 700)) else { throw Failure(text: "플러그인 창을 만들지 못함") }
    let w = NSWindow(contentRect: NSRect(origin: .zero, size: v.frame.size), styleMask: [.titled, .closable, .miniaturizable], backing: .buffered, defer: false)
    w.title = p.name == "solo" ? "솔로 소리 (세럼)" : "왼손 소리 (세럼)"
    w.isReleasedWhenClosed = false
    w.contentView = v
    w.center()
    NotificationCenter.default.addObserver(forName: NSWindow.willCloseNotification, object: w, queue: .main) { _ in
        w.contentView = nil
        p.window = nil
        say(["event": "window", "part": p.name, "open": false])
    }
    p.window = w
    NSApp.activate(ignoringOtherApps: true)
    w.makeKeyAndOrderFront(nil)
    say(["event": "window", "part": p.name, "open": true])
}

// ---------- sounds: Serum keeps its state in the form of its own preset files

func chunk(_ p: Part) throws -> [String: Any] {
    guard let s = p.unit?.auAudioUnit.fullState, s["vstdata"] is Data else { throw Failure(text: "이 악기의 소리는 저장하거나 불러올 수 없음") }
    return s
}

func loadSound(_ p: Part, _ path: String) throws {
    let s = try chunk(p), ours = s["vstdata"] as! Data
    guard var d = FileManager.default.contents(atPath: path), d.count > 60, d.prefix(4) == Data("CcnK".utf8), d[8..<12] == Data("FPCh".utf8), d[16..<20] == Data("XfsX".utf8)
    else { throw Failure(text: "세럼의 소리 파일(.fxp)이 아님") }
    let big = { (x: Int) in Data([24, 16, 8, 0].map { UInt8(x >> $0 & 255) }) }
    d.replaceSubrange(4..<8, with: big(d.count - 8))                              // Serum's own files count these eight bytes and the plug-in then refuses them
    d.replaceSubrange(24..<28, with: ours[24..<28])
    p.quiet()
    var n = s
    n["vstdata"] = d
    n["name"] = String(decoding: d[28..<56].prefix { $0 != 0 }, as: UTF8.self)
    var x: CFPropertyList = n as CFDictionary                                     // set through AUAudioUnit.fullState it is taken without an error and changes nothing
    let e = AudioUnitSetProperty(p.unit!.audioUnit, kAudioUnitProperty_ClassInfo, kAudioUnitScope_Global, 0, &x, UInt32(MemoryLayout<CFPropertyList>.size))
    guard e == noErr else { throw Failure(text: "세럼이 이 소리를 받지 않음(\(e))") }
}

func saveSound(_ p: Part, _ path: String, _ name: String) throws {
    guard var d = try chunk(p)["vstdata"] as? Data else { return }
    if !name.isEmpty {                                                            // 28 bytes for the name in the file, the last one zero
        var n = [UInt8](repeating: 0, count: 28), used = 0
        for c in name { let b = Array(String(c).utf8); if used + b.count > 27 { break }; n.replaceSubrange(used..<used + b.count, with: b); used += b.count }
        d.replaceSubrange(d.startIndex + 28..<d.startIndex + 56, with: n)
    }
    try d.write(to: URL(fileURLWithPath: path), options: .atomic)
}

func values(_ p: Part, _ names: [String]) -> [[String: Any]] {
    let all = p.unit?.auAudioUnit.parameterTree?.allParameters ?? []
    return names.compactMap { n in
        guard let a = all.first(where: { $0.displayName == n }) else { return nil }
        var v = a.value                                                           // the tree remembers old values when a sound is loaded: ask the plug-in itself
        AudioUnitGetParameter(p.unit!.audioUnit, AudioUnitParameterID(truncatingIfNeeded: a.address), kAudioUnitScope_Global, 0, &v)
        let span = a.maxValue - a.minValue
        return ["name": n, "value": span > 0 ? (v - a.minValue) / span : 0, "text": a.string(fromValue: &v)]
    }
}

// ---------- MIDI

var client = MIDIClientRef(), input = MIDIPortRef(), keysOut = MIDIEndpointRef()
var live = false, keyboard = "auto"                                               // keyboard: name of the chosen one, "auto" the first there is, "" none
var linked: [MIDIEndpointRef: Int] = [:]                                          // 1 solo, 2 left, 3 keyboard
let midiLock = NSLock()

func title(_ e: MIDIObjectRef) -> String {
    var s: Unmanaged<CFString>?
    if MIDIObjectGetStringProperty(e, kMIDIPropertyDisplayName, &s) == noErr, let x = s?.takeRetainedValue() { return x as String }
    return ""
}

func sources() -> [(MIDIEndpointRef, String)] { (0..<MIDIGetNumberOfSources()).map { let e = MIDIGetSource($0); return (e, title(e)) } }

func isKeyboard(_ n: String) -> Bool {                                          // the buttons of a DJ controller (DDJ) send notes too
    let x = n.lowercased()
    return !["live solo", "web keys", "iac", "fl studio", "transport", "ddj"].contains { x.contains($0) }
}

func key(_ a: UInt8, _ b: UInt8, _ c: UInt8) {
    if live {
        var list = MIDIPacketList()
        let p = MIDIPacketListInit(&list)
        _ = MIDIPacketListAdd(&list, MemoryLayout<MIDIPacketList>.size, p, 0, 3, [a, b, c])
        MIDIReceived(keysOut, &list)
    } else {
        parts["left"]!.midi(a, b, c)
        tell("left", a, b, c)
    }
}

func tell(_ who: String, _ a: UInt8, _ b: UInt8, _ c: UInt8) {
    let k = a & 0xF0
    if k == 0x90 || k == 0x80 { say(["event": "note", "part": who, "on": k == 0x90 && c > 0, "pitch": Int(b), "velocity": Int(c), "t": ProcessInfo.processInfo.systemUptime * 1000]) }
}

var pressed = Set<UInt8>()                                                        // what the MIDI keyboard holds down
let pressedLock = NSLock()
func letGo() {
    pressedLock.lock(); let all = pressed; pressed = []; pressedLock.unlock()
    for p in all { key(0x80, p, 0) }
    key(0xB0, 64, 0)
}

func link() {
    midiLock.lock(); defer { midiLock.unlock() }
    let now = sources(), mine = keyboard == "auto" ? now.first { isKeyboard($0.1) }?.1 ?? "" : keyboard
    for (e, _) in linked where !now.contains(where: { $0.0 == e }) {              // it has gone: what it held down must not go on
        let k = linked.removeValue(forKey: e)
        if k == 1 { parts["solo"]!.quiet() } else if k == 2 { parts["left"]!.quiet() } else { letGo() }
    }
    for (e, n) in now {
        let want = n.contains("live solo out") ? 1 : n.contains("live solo left") ? 2 : !mine.isEmpty && n == mine ? 3 : 0
        if linked[e] == want || (want == 0 && linked[e] == nil) { continue }
        if let k = linked[e] { MIDIPortDisconnectSource(input, e); linked[e] = nil; if k == 3 { letGo() } }
        if want > 0, MIDIPortConnectSource(input, e, UnsafeMutableRawPointer(bitPattern: want)) == noErr { linked[e] = want }
    }
    say(["event": "keyboards", "names": now.map { $0.1 }.filter(isKeyboard), "chosen": mine])
}

func midi() throws {
    guard MIDIClientCreateWithBlock("studio" as CFString, &client, { n in
        if n.pointee.messageID == .msgSetupChanged { DispatchQueue.main.async(execute: link) }
    }) == noErr, MIDISourceCreate(client, "web keys" as CFString, &keysOut) == noErr,
    MIDIInputPortCreateWithBlock(client, "studio in" as CFString, &input, { list, ref in
        let from = Int(bitPattern: ref)
        for p in list.unsafeSequence() {
            let n = min(Int(p.pointee.length), 256)                               // Swift sees 256 bytes of a packet; only a system-exclusive message is longer
            withUnsafeBytes(of: p.pointee.data) { d in
                var i = 0
                while i < n {
                    let a = d[i], k = a & 0xF0
                    if a < 0x80 || a >= 0xF0 { i += 1; continue }
                    let size = k == 0xC0 || k == 0xD0 ? 2 : 3
                    if i + size > n { break }
                    let b = d[i + 1], c = size == 3 ? d[i + 2] : 0
                    i += size
                    guard k == 0x90 || k == 0x80 || (k == 0xB0 && b == 64) else { continue }
                    if from == 3 {
                        pressedLock.lock(); if k == 0x90 && c > 0 { pressed.insert(b) } else if k != 0xB0 { pressed.remove(b) }; pressedLock.unlock()
                        key(a, b, c)
                    } else {
                        let who = from == 1 ? "solo" : "left"
                        parts[who]!.midi(a, b, c)
                        tell(who, a, b, c)
                    }
                }
            }
        }
    }) == noErr else { throw Failure(text: "맥의 MIDI를 열지 못함") }
    link()
}

// ---------- commands

func act(_ m: [String: Any]) {
    let id = m["id"] ?? NSNull()
    func ok(_ x: [String: Any] = [:]) { say(["id": id, "ok": true].merging(x) { $1 }) }
    func fail(_ e: Error) { say(["id": id, "ok": false, "error": (e as? Failure)?.text ?? e.localizedDescription]) }
    do {
        switch m["cmd"] as? String ?? "" {
        case "load":
            let p = try part(m)
            load(p, m["path"] as? String ?? "", m["program"] as? Int ?? 0) { e in
                if let e = e { return fail(e) }
                do { try start(); ok() } catch { fail(error) }
            }
        case "render": render(m) { e, x in if let e = e { fail(e) } else { ok(x) } }
        case "keys":                                                              // [[1 or 0, pitch, velocity], ...]; pedal: [2, value, 0]
            for k in m["keys"] as? [[Int]] ?? [] where k.count == 3 && k[1] >= 0 && k[1] < 128 && k[2] >= 0 && k[2] < 128 {
                if k[0] == 2 { key(0xB0, 64, UInt8(k[1])) } else { key(k[0] == 1 ? 0x90 : 0x80, UInt8(k[1]), UInt8(k[2])) }
            }
        case "hear":                                                              // tries a part's sound
            let p = try part(m)
            for k in m["keys"] as? [[Int]] ?? [] where k.count == 3 && k[1] >= 0 && k[1] < 128 && k[2] >= 0 && k[2] < 128 { p.midi(k[0] == 1 ? 0x90 : 0x80, UInt8(k[1]), UInt8(k[2])) }
        case "live":
            live = m["on"] as? Bool ?? false
            parts.values.forEach { $0.quiet() }
            ok()
        case "keyboard": keyboard = m["name"] as? String ?? "auto"; link(); ok()
        case "volume": try part(m).mixer.outputVolume = Float(max(0, min(1.5, m["value"] as? Double ?? 1))); ok()
        case "sound": try loadSound(try part(m), m["path"] as? String ?? ""); ok()
        case "save": try saveSound(try part(m), m["path"] as? String ?? "", m["name"] as? String ?? ""); ok()
        case "values": ok(["values": values(try part(m), m["names"] as? [String] ?? [])])
        case "set":
            let all = try part(m).unit?.auAudioUnit.parameterTree?.allParameters ?? []
            guard let a = all.first(where: { $0.displayName == m["name"] as? String }) else { throw Failure(text: "없는 조절값") }
            a.value = a.minValue + (a.maxValue - a.minValue) * Float(max(0, min(1, m["value"] as? Double ?? 0)))
            ok()
        case "window": let p = try part(m); if m["open"] as? Bool ?? true { try open(p) } else { p.window?.close() }; ok()
        case "quiet": parts.values.forEach { $0.quiet() }; ok()
        case "levels":
            ok(["levels": parts.mapValues { p -> Double in let x = Double(p.peak); p.peak = 0; return x }, "running": engine.isRunning,
                "latency": engine.outputNode.presentationLatency * 1000])
        default: throw Failure(text: "모르는 명령")
        }
    } catch { fail(error) }
}

func again(_ first: Bool) {                                                       // the new device may need a moment, or there is none yet
    do { try start() } catch {
        if first { say(["event": "error", "text": "소리 장치가 바뀌어 소리가 멈췄습니다. 장치가 준비되면 이어집니다: \(error.localizedDescription)"]) }
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { again(false) }
    }
}

NSApplication.shared.setActivationPolicy(.accessory)                             // a window when asked for, nothing in the Dock
for p in parts.values { engine.attach(p.mixer); engine.connect(p.mixer, to: engine.mainMixerNode, format: format) }
NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main) { _ in      // headphones put in or taken out
    again(true)
}
if !CommandLine.arguments.contains("--files") {                                  // with it: renders only, and takes no part in the Mac's MIDI
    do { try midi() } catch { say(["event": "error", "text": (error as? Failure)?.text ?? "\(error)"]); exit(1) }
}
Thread.detachNewThread {
    while let l = readLine() {
        autoreleasepool {
            guard let m = (try? JSONSerialization.jsonObject(with: Data(l.utf8))) as? [String: Any] else { return }
            if m["cmd"] as? String == "keys" { act(m) } else { DispatchQueue.main.async { act(m) } }    // keys do not wait for a window being drawn
        }
    }
    DispatchQueue.main.async { parts.values.forEach { $0.quiet() }; engine.stop(); exit(0) }
}
say(["event": "ready"])
NSApp.run()
