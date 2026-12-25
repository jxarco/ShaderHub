import { MICROPHONE, WEBCAM, type Channel } from '@/format/project';
import type { ResolvedPass } from './declared';
import { channelName, isRemote, type TextureUrl } from './textures';
import type { Diagnostic } from './types';

/** What changes while a shader runs, and is not the shader: keys, sounds and videos. The backends only see textures. */

/** The picture of an input, right now. */
export interface InputFrame {
    width: number;
    height: number;
    /** RGBA, from the first row that the code reads. */
    source: Uint8Array | HTMLVideoElement;
}

type LiveChannel = Exclude<Channel, null | { kind: 'pass' | 'texture' | 'cubemap' }>;

const isLive = (channel: Channel): channel is LiveChannel => channel?.kind === 'keyboard' || channel?.kind === 'sound' || channel?.kind === 'video';
export const inputKey = (channel: LiveChannel) => (channel.kind === 'keyboard' ? 'keyboard' : `${channel.kind} ${channel.asset}`);

const KEYS = 256;
/** Rows of the keyboard: held down, pressed in this frame, and switched with each press. */
const KEY_ROWS = 3;
const BINS = 512;

/** Why a camera or a microphone does not open, by the name of the error. */
const DEVICE_PROBLEMS: Record<string, string> = {
    NotAllowedError: 'it is blocked for this page. Allow it in the settings of the browser and reload',
    NotFoundError: 'there is none in this device',
    NotReadableError: 'another application may be using it'
};

async function openDevice(device: string): Promise<MediaStream> {
    // Browsers only offer them to pages with https
    if (!navigator.mediaDevices) throw new Error('this browser does not offer it here');
    try {
        return await navigator.mediaDevices.getUserMedia(device === WEBCAM ? { video: true } : { audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    } catch (error) {
        throw new Error(DEVICE_PROBLEMS[(error as DOMException).name] ?? 'the browser could not open it');
    }
}

/** A sound or a video, with what people do to it. */
export class Player {
    /** The browser waits for a click before playing anything with sound. */
    blocked = false;
    muted: boolean;
    private problem: Promise<string | null> | null = null;
    private stream: MediaStream | null = null;
    private analyser: AnalyserNode | null = null;
    private volume: GainNode | null = null;
    private readonly nodes: AudioNode[] = [];
    private readonly element: HTMLVideoElement;
    private readonly bytes = new Uint8Array(BINS * 2 * 4);
    private readonly samples = new Uint8Array(1024);
    private shown = -1;
    private closed = false;

    constructor(
        readonly kind: 'sound' | 'video',
        private readonly asset: string,
        private readonly urlOf: TextureUrl,
        private readonly context: () => AudioContext,
        private readonly changed: () => void
    ) {
        // A video element plays sounds too
        this.element = document.createElement('video');
        Object.assign(this.element, { loop: true, playsInline: true, crossOrigin: 'anonymous', preload: 'auto' });
        this.muted = kind === 'video';
        this.element.muted = this.muted;
        for (const name of ['play', 'pause']) this.element.addEventListener(name, changed);
        for (let i = 3; i < this.bytes.length; i += 4) this.bytes[i] = 255;
    }

    /** The ones that come from a device do not stop or go back. */
    get live() {
        return this.asset === MICROPHONE || this.asset === WEBCAM;
    }

    get playing() {
        return this.live ? this.stream !== null : !this.element.paused;
    }

    /** What went wrong, or null. */
    load(): Promise<string | null> {
        this.problem ??= this.open().then(
            () => null,
            (error: unknown) => (error instanceof Error ? error.message : String(error))
        );
        return this.problem;
    }

    private async open() {
        if (this.live) {
            const stream = await openDevice(this.asset);
            if (this.closed) return stream.getTracks().forEach((track) => track.stop());
            this.stream = stream;
            if (this.kind === 'sound') this.listen(this.context().createMediaStreamSource(stream));
            else this.element.srcObject = stream;
        } else {
            const url = await this.urlOf(this.asset);
            if (this.closed) return;
            await new Promise<void>((resolve, reject) => {
                this.element.addEventListener('loadeddata', () => resolve(), { once: true });
                this.element.addEventListener('error', () => reject(new Error(isRemote(url) ? 'its site does not allow it, or it cannot be played' : 'it cannot be played')), { once: true });
                this.element.src = url;
            });
            if (this.kind === 'sound') {
                const context = this.context();
                this.listen(context.createMediaElementSource(this.element));
                this.volume = context.createGain();
                this.analyser!.connect(this.volume).connect(context.destination);
                this.nodes.push(this.volume);
            }
        }
        if (!this.closed && (this.kind === 'video' || !this.live)) await this.play();
        this.changed();
    }

    private listen(source: AudioNode) {
        this.analyser = this.context().createAnalyser();
        source.connect(this.analyser);
        this.nodes.push(source, this.analyser);
    }

    async play() {
        if (this.closed) return;
        try {
            if (this.kind === 'sound') void this.context().resume();
            await this.element.play();
            this.blocked = false;
        } catch (error) {
            this.blocked = error instanceof DOMException && error.name === 'NotAllowedError';
        }
        this.changed();
    }

    pause() {
        this.element.pause();
    }

    rewind() {
        if (!this.live && this.element.readyState) this.element.currentTime = 0;
    }

    /** Sends what it plays somewhere else too. Returns how to stop, or null if it is not a sound that can be heard. */
    sendTo(place: AudioNode): (() => void) | null {
        const { volume } = this;
        if (!volume) return null;
        volume.connect(place);
        return () => volume.disconnect(place);
    }

    mute(muted: boolean) {
        this.muted = muted;
        this.element.muted = this.kind === 'video' && muted;
        // Before the volume, so the shader keeps hearing it
        if (this.volume) this.volume.gain.value = muted ? 0 : 1;
        this.changed();
    }

    /** Null when it has not changed. */
    frame(): InputFrame | null {
        if (this.kind === 'video') {
            const { element } = this;
            if (element.readyState < 2 || !element.videoWidth || element.currentTime === this.shown) return null;
            this.shown = element.currentTime;
            return { width: element.videoWidth, height: element.videoHeight, source: element };
        }
        if (this.analyser) {
            this.analyser.getByteFrequencyData(this.samples);
            this.writeRow(0);
            this.analyser.getByteTimeDomainData(this.samples);
            this.writeRow(1);
        }
        return { width: BINS, height: 2, source: this.bytes };
    }

    private writeRow(row: number) {
        for (let i = 0; i < BINS; i++) this.bytes.fill(this.samples[i], (row * BINS + i) * 4, (row * BINS + i) * 4 + 3);
    }

    close() {
        this.closed = true;
        this.element.pause();
        this.element.removeAttribute('src');
        this.element.srcObject = null;
        this.element.load();
        this.stream?.getTracks().forEach((track) => track.stop());
        for (const node of this.nodes) node.disconnect();
    }
}

export class Inputs {
    private readonly players = new Map<string, Player>();
    private readonly keys = new Uint8Array(KEYS * KEY_ROWS * 4);
    private keysChanged = true;
    /** Keys that went up before any frame could see them down. */
    private readonly tapped = new Set<number>();
    private audio: AudioContext | null = null;
    private paused = false;
    /** Whether the project reads the keyboard. */
    usesKeyboard = false;

    private readonly listeners = new Set<() => void>();
    private readonly changed = () => this.listeners.forEach((listener) => listener());

    constructor(private readonly urlOf: TextureUrl) {}

    /** Tells when a sound or a video starts, stops, gets muted, or waits for a click. Returns how to stop. */
    subscribe(listener: () => void): () => void {
        this.listeners.add(listener);
        return () => void this.listeners.delete(listener);
    }

    /** Opens what the passes read, closes what they no longer do, and says what did not work. */
    async load(passes: ResolvedPass[]): Promise<Diagnostic[]> {
        const uses = passes.flatMap((pass) => pass.channels.flatMap((channel, i) => (isLive(channel) ? [{ pass, channel, i }] : [])));
        const wanted = new Set(uses.map(({ channel }) => inputKey(channel)));
        this.usesKeyboard = wanted.has('keyboard');
        for (const [key, player] of this.players) {
            if (wanted.has(key)) continue;
            player.close();
            this.players.delete(key);
        }
        const problems = await Promise.all(
            uses.map(({ channel }) => {
                if (channel.kind === 'keyboard') return null;
                const key = inputKey(channel);
                let player = this.players.get(key);
                if (!player) {
                    player = new Player(channel.kind, channel.asset, this.urlOf, () => (this.audio ??= new AudioContext()), this.changed);
                    this.players.set(key, player);
                }
                return player.load().then((problem) => {
                    if (this.paused) player.pause();
                    return problem;
                });
            })
        );
        this.changed();
        return uses.flatMap(({ pass, channel, i }, use) => {
            const problem = problems[use];
            if (!problem) return [];
            const { name, ...place } = channelName(pass, i);
            const what = channel.kind !== 'keyboard' && (channel.asset === WEBCAM || channel.asset === MICROPHONE) ? `The ${channel.asset} in ${name}` : name;
            return [{ ...place, message: `${what} could not be opened: ${problem}` }];
        });
    }

    player(channel: Channel): Player | null {
        return isLive(channel) ? (this.players.get(inputKey(channel)) ?? null) : null;
    }

    /** Whether something is waiting for a click. */
    get blocked() {
        return [...this.players.values()].some(({ blocked }) => blocked);
    }

    /** After a click, which is when the browser allows it. */
    unblock() {
        for (const player of this.players.values()) if (player.blocked) void player.play();
    }

    /** Each picture that changed since the last time. */
    *frames(): Generator<[string, InputFrame]> {
        if (this.usesKeyboard && this.keysChanged) {
            this.keysChanged = false;
            yield ['keyboard', { width: KEYS, height: KEY_ROWS, source: this.keys }];
        }
        for (const [key, player] of this.players) {
            const frame = player.frame();
            if (frame) yield [key, frame];
        }
    }

    /** The sounds of the project as they are heard, to record them. Null without any. */
    listen(): { track: MediaStreamAudioTrack; stop: () => void } | null {
        if (!this.audio) return null;
        const place = this.audio.createMediaStreamDestination();
        const stops = [...this.players.values()].flatMap((player) => player.sendTo(place) ?? []);
        if (!stops.length) return null;
        return { track: place.stream.getAudioTracks()[0] as MediaStreamAudioTrack, stop: () => stops.forEach((stop) => stop()) };
    }

    /** Has the same keys down, and switched, as others. */
    follow(other: Inputs) {
        this.keys.set(other.keys);
        this.keysChanged = true;
    }

    private setKey(code: number, row: number, on: boolean) {
        this.keys.fill(on ? 255 : 0, (row * KEYS + code) * 4, (row * KEYS + code) * 4 + 4);
        this.keysChanged = true;
    }

    press(code: number) {
        if (code < 0 || code >= KEYS || this.keys[code * 4]) return;
        this.setKey(code, 0, true);
        this.setKey(code, 1, true);
        this.setKey(code, 2, !this.keys[(2 * KEYS + code) * 4]);
    }

    release(code: number) {
        if (code < 0 || code >= KEYS) return;
        if (this.keys[(KEYS + code) * 4]) this.tapped.add(code);
        else this.setKey(code, 0, false);
    }

    releaseAll() {
        this.keys.fill(0, 0, KEYS * 4);
        this.keysChanged = true;
    }

    /** A press only lasts for one frame. */
    endFrame() {
        const row = this.keys.subarray(KEYS * 4, 2 * KEYS * 4);
        if (!row.some(Boolean)) return;
        row.fill(0);
        this.keysChanged = true;
        for (const code of this.tapped) this.setKey(code, 0, false);
        this.tapped.clear();
    }

    setPaused(paused: boolean) {
        if (paused === this.paused) return;
        this.paused = paused;
        for (const player of this.players.values()) {
            if (player.live) continue;
            if (paused) player.pause();
            else void player.play();
        }
    }

    restart() {
        this.keys.fill(0);
        this.keysChanged = true;
        for (const player of this.players.values()) player.rewind();
    }

    close() {
        for (const player of this.players.values()) player.close();
        this.players.clear();
        void this.audio?.close();
    }
}
