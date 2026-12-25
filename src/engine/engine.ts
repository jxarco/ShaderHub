import { hasCamera, isDrawable, MICROPHONE, outputPass, WEBCAM, type Channel, type Language, type Project } from '@/format/project';
import { DEFAULT_SAMPLES } from './antialiasing';
import { resolveProject } from './declared';
import { Inputs } from './inputs';
import { createInspection, type InspectMode, type InspectTarget, type ValueType } from './inspect';
import { OrbitCamera } from './orbit-camera';
import type { TextureUrl } from './textures';
import type { Backend, Diagnostic, MouseState } from './types';
import { WebGLBackend } from './webgl/backend';
import { WebGPUBackend } from './webgpu/backend';
import { SCREEN_SIZE } from './webgpu/source';

export interface EngineStats {
    time: number;
    fps: number;
    width: number;
    height: number;
}

export interface Size {
    width: number;
    height: number;
}

/** A canvas pixel, from the top left. */
export interface Pixel {
    x: number;
    y: number;
}

export interface Probe extends Pixel {
    /** Size of the canvas it was read from. */
    width: number;
    height: number;
    /** Null where the inspected code did not run. */
    values: number[] | null;
}

export type InspectionOutcome = {
    expression: string;
    /** The pass that runs it, which is not the one with the code when that is in Common. */
    passId?: string;
} & ({ status: 'shown'; type: ValueType } | { status: 'broken' | 'unsupported' });

export interface EngineEvents {
    /** After drawing a frame. Paused engines only draw when something changes. */
    onFrame?: () => void;
    onStats?: (stats: EngineStats) => void;
    onProbe?: (probe: Probe | null) => void;
    onLost?: (reason: string) => void;
}

export interface EngineOptions {
    /** Leave the wheel to the page, for a canvas in the middle of a text. */
    ignoreWheel?: boolean;
    /** Where to find the image of a texture channel. */
    textureUrl?: TextureUrl;
    /** How many times to draw each pixel of a mesh, for smooth edges. The device may do fewer. */
    samples?: number;
    /** How much of the resolution of the screen to use, from 0 to 1. */
    resolution?: number;
    /** A fixed size, in pixels, for a canvas that is not in the page. It has no loop: use `drawAt`. */
    size?: Size;
}

const MAX_PIXEL_RATIO = 2;
const STATS_INTERVAL = 200;
/** Reading back from the GPU is slow, and nobody reads numbers faster than this. */
const PROBE_INTERVAL = 80;
const MAX_DELTA = 0.25;
/** While the canvas changes size, code that depends on it waits. */
const RESIZE_DELAY = 200;
/** How long to wait for the images of a project before showing it without them. */
const IMAGE_PATIENCE = 600;

export type Intrusion = 'sound' | 'microphone' | 'webcam';

/** What people would notice if a project started to run by itself: a noise, or the browser asking for permission. */
export function intrusions(project: Project): Intrusion[] {
    const found = resolveProject(project).project.passes.flatMap(({ channels }) =>
        channels.flatMap((channel: Channel): Intrusion[] => {
            if (channel?.kind === 'sound') return [channel.asset === MICROPHONE ? 'microphone' : 'sound'];
            return channel?.kind === 'video' && channel.asset === WEBCAM ? ['webcam'] : [];
        })
    );
    return [...new Set(found)];
}

/** Runs a project on a canvas: time, input, camera and the frame loop. Knows nothing about the UI. */
export class Engine {
    static async create(canvas: HTMLCanvasElement, language: Language, events: EngineEvents = {}, options: EngineOptions = {}): Promise<Engine> {
        const lost = (reason: string) => events.onLost?.(reason);
        const textureUrl = options.textureUrl ?? ((asset: string) => asset);
        const { samples = DEFAULT_SAMPLES } = options;
        const backend = language === 'wgsl' ? await WebGPUBackend.create(canvas, lost, textureUrl, samples) : WebGLBackend.create(canvas, lost, textureUrl, samples);
        return new Engine(canvas, backend, events, options);
    }

    /** The keyboard, and the sounds and videos that the project reads. */
    readonly inputs: Inputs;
    private readonly camera = new OrbitCamera();
    private readonly mouse: MouseState = { pos: [0, 0], start: [0, 0], press: -1, click: -1, scroll: 0 };
    private readonly abort = new AbortController();
    private readonly observer: ResizeObserver;
    private project: Project | null = null;
    /** The last one that was asked for, even if it is still loading. */
    private latest: Project | null = null;
    private resizing = 0;
    /** Pass shown instead of the final result. */
    private viewed: string | null = null;
    /** Which slice of the volumes to show, from 0 to 1. */
    private slice = 0.5;
    private request = 0;
    private paused = false;
    /** Draw once more even if paused. The inspection alone can be redrawn without advancing any pass. */
    private dirty: 'all' | 'inspection' | null = 'all';
    private inspecting = false;
    private inspectMode: InspectMode = 'direct';
    private inspectRequest = 0;
    private projectRequest = 0;
    private probe: Pixel | null = null;
    private probeAt = 0;
    private probeStale = false;
    private reading = false;
    private delta = 0;
    private readonly born = Date.now();
    private last = performance.now();
    private time = 0;
    private frame = 0;
    private fps = 0;
    private frames = 0;
    private statsAt = performance.now();
    private touched = false;
    /** Who wants every frame, right after it is drawn. */
    private readonly watchers = new Set<() => void>();
    private pointer: { id: number; x: number; y: number } | null = null;

    private constructor(
        private readonly canvas: HTMLCanvasElement,
        private readonly backend: Backend,
        private readonly events: EngineEvents,
        private options: EngineOptions
    ) {
        this.inputs = new Inputs(options.textureUrl ?? ((asset) => asset));
        this.inputs.subscribe(() => (this.dirty = 'all'));
        this.observer = new ResizeObserver(() => this.resize());
        this.resize();
        if (options.size) return;
        this.observer.observe(canvas);
        this.listen();
        this.request = requestAnimationFrame(this.tick);
    }

    async setProject(project: Project): Promise<Diagnostic[]> {
        const request = ++this.projectRequest;
        this.latest = project;
        const resolved = resolveProject(project);
        let diagnostics: Diagnostic[];
        let patience = 0;
        const show = () => {
            if (this.abort.signal.aborted || request !== this.projectRequest) return;
            this.project = project;
            this.dirty = 'all';
        };
        try {
            const opening = this.inputs.load(resolved.project.passes.filter(isDrawable));
            diagnostics = await this.backend.setProject(resolved.project, () => (patience = window.setTimeout(show, IMAGE_PATIENCE)));
            diagnostics.push(...(await opening));
        } catch (error) {
            // Disposing the engine interrupts any compile still running
            if (this.abort.signal.aborted) return [];
            throw error;
        }
        clearTimeout(patience);
        // A slow image can make an old project finish after a newer one
        if (this.abort.signal.aborted || request !== this.projectRequest) return [];
        show();
        return [...resolved.diagnostics, ...diagnostics];
    }

    /** Shows new values for the uniforms right away. The code still needs setProject. */
    setValues(project: Project) {
        this.backend.setValues(resolveProject(project).project);
        this.dirty = 'all';
    }

    /** Shows the value of an expression instead of the result. The project can be newer than the one running. */
    async inspect(project: Project, target: InspectTarget): Promise<InspectionOutcome | null> {
        const request = ++this.inspectRequest;
        const inspection = createInspection(project, target);
        let result;
        try {
            result = inspection ? await this.backend.inspect(inspection) : (void this.backend.inspect(null), 'unsupported' as const);
        } catch (error) {
            if (this.abort.signal.aborted) return null;
            throw error;
        }
        if (this.abort.signal.aborted || request !== this.inspectRequest) return null;
        // Code that is broken for a moment keeps its last picture
        if (result !== 'broken') this.inspecting = result !== 'unsupported';
        this.dirty ??= 'inspection';
        this.probeStale = true;
        const place = { expression: inspection?.expression ?? '', passId: inspection?.passId };
        return typeof result === 'string' ? { status: result, ...place } : { status: 'shown', type: result, ...place };
    }

    stopInspecting() {
        this.inspectRequest++;
        this.inspecting = false;
        this.dirty ??= 'inspection';
        void this.backend.inspect(null);
    }

    setInspectMode(mode: InspectMode) {
        this.inspectMode = mode;
        this.dirty ??= 'inspection';
    }

    /** The inspected value at a pixel of the last frame. Null where the code did not run. */
    valueAt({ x, y }: Pixel): Promise<number[] | null> {
        return this.backend.readInspection(Math.min(this.canvas.width - 1, x), Math.max(0, this.canvas.height - 1 - y));
    }

    /** Which pixel to read while inspecting. */
    setProbe(pixel: Pixel | null) {
        this.probe = pixel;
        this.probeStale = true;
        if (!pixel) this.events.onProbe?.(null);
    }

    private readProbe(now: number) {
        const { probe, canvas } = this;
        if (!probe || !this.inspecting || this.reading || !this.probeStale || now - this.probeAt < PROBE_INTERVAL) return;
        const x = Math.min(canvas.width - 1, Math.max(0, Math.floor(probe.x)));
        const y = Math.min(canvas.height - 1, Math.max(0, Math.floor(probe.y)));
        this.reading = true;
        this.probeStale = false;
        this.probeAt = now;
        this.backend
            .readInspection(x, canvas.height - 1 - y)
            .then((values) => {
                if (this.probe && this.inspecting && !this.abort.signal.aborted) this.events.onProbe?.({ x, y, width: canvas.width, height: canvas.height, values });
            })
            .catch(() => {
                // The texture was replaced while reading: the next read gets the new one
                this.probeStale = true;
            })
            .finally(() => (this.reading = false));
    }

    /** Changes how it draws without starting again. Smooth edges need setProject after this. */
    adjust({ samples = DEFAULT_SAMPLES, resolution = 1 }: Pick<EngineOptions, 'samples' | 'resolution'>) {
        if (samples !== this.options.samples) this.backend.setSamples(samples);
        const resized = resolution !== this.options.resolution;
        this.options = { ...this.options, samples, resolution };
        if (resized) this.resize();
        this.dirty = 'all';
    }

    setPaused(paused: boolean) {
        this.inputs.setPaused(paused);
        this.paused = paused;
    }

    restart() {
        this.time = 0;
        this.frame = 0;
        this.centerMouse();
        this.inputs.restart();
        this.backend.reset();
        this.dirty = 'all';
    }

    /** Turns the camera as if the pointer had moved this far, in CSS pixels. */
    orbit(dx: number, dy: number) {
        if (!this.project || !hasCamera(this.project)) return;
        const speed = Math.PI / this.canvas.clientHeight;
        this.camera.rotate(dx * speed, dy * speed);
        this.dirty = 'all';
    }

    view(passId: string | null) {
        this.viewed = passId;
        this.dirty = 'all';
    }

    /** Shows the volumes cut at another depth, from 0 to 1. The passes stay as they are. */
    setSlice(depth: number) {
        this.slice = Math.min(0.9999, Math.max(0, depth));
        this.dirty ??= 'inspection';
    }

    /** Copies a pass, or the final result, to a 2D canvas. */
    capture(target: HTMLCanvasElement, passId?: string) {
        const id = passId ?? this.outputId();
        if (!id || !this.canvas.width) return;
        // The canvas can only be read in the same task that draws it
        this.backend.present(id);
        this.copyTo(target);
        this.present();
    }

    /** Copies what the canvas shows, whatever it is, to a 2D canvas. */
    snapshot(target: HTMLCanvasElement) {
        this.present();
        this.copyTo(target);
    }

    private copyTo(target: HTMLCanvasElement) {
        const context = target.getContext('2d');
        if (!context) return;
        const scale = Math.max(target.width / this.canvas.width, target.height / this.canvas.height);
        const [width, height] = [this.canvas.width * scale, this.canvas.height * scale];
        context.imageSmoothingQuality = 'high';
        context.drawImage(this.canvas, (target.width - width) / 2, (target.height - height) / 2, width, height);
    }

    get size(): Size {
        return { width: this.canvas.width, height: this.canvas.height };
    }

    /** The moment of the last frame, in seconds. */
    get moment() {
        return this.time;
    }

    /** Calls back after each frame, when `snapshot` can copy it. Returns how to stop. */
    watch(watcher: () => void): () => void {
        this.watchers.add(watcher);
        return () => void this.watchers.delete(watcher);
    }

    /** Looks at the same thing as another engine, from the same place. */
    follow(other: Engine) {
        this.camera.copy(other.camera);
        this.viewed = other.viewed;
        this.slice = other.slice;
        this.inputs.follow(other.inputs);
        this.mouse.scroll = other.mouse.scroll;
        if (!other.touched) return;
        this.touched = true;
        const place = ([x, y]: [number, number]): [number, number] => [(x / other.canvas.width) * this.canvas.width, (y / other.canvas.height) * this.canvas.height];
        this.mouse.pos = place(other.mouse.pos);
        this.mouse.start = place(other.mouse.start);
    }

    /** Draws one frame at an exact moment. */
    drawAt(time: number, delta: number, frame: number) {
        this.time = time;
        this.delta = delta;
        this.frame = frame;
        this.fps = Math.round(1 / delta);
        this.draw(this.born + time * 1000);
    }

    private draw(now: number, onlyInspection = false) {
        for (const [key, frame] of this.inputs.frames()) this.backend.setInput(key, frame);
        const today = new Date(now);
        this.backend.render({
            time: this.time,
            timeDelta: this.delta,
            frame: this.frame,
            refreshRate: this.fps,
            date: [today.getFullYear(), today.getMonth(), today.getDate(), (today.getTime() % 864e5) / 1000],
            mouse: this.mouse,
            scene: this.camera.scene(this.canvas.width / this.canvas.height),
            slice: this.slice
        }, onlyInspection);
        this.present();
    }

    dispose() {
        this.abort.abort();
        cancelAnimationFrame(this.request);
        this.observer.disconnect();
        clearTimeout(this.resizing);
        this.inputs.close();
        this.backend.dispose();
    }

    private outputId() {
        return this.project && (outputPass(this.project)?.id ?? null);
    }

    private present() {
        if (this.inspecting) return this.backend.presentInspection(this.inspectMode);
        const viewed = this.project?.passes.some((pass) => pass.id === this.viewed) ? this.viewed : null;
        const id = viewed ?? this.outputId();
        if (id) this.backend.present(id);
    }

    private tick = (now: number) => {
        this.request = requestAnimationFrame(this.tick);
        // A hidden tab stops the loop: do not jump ahead when it comes back
        const delta = Math.min(MAX_DELTA, Math.max(0, (now - this.last) / 1000));
        this.last = now;

        if (this.project && (!this.paused || this.dirty)) {
            // Paused frames repeat the last step, so nothing drifts while you look
            if (!this.paused) this.delta = delta;
            this.draw(Date.now(), this.paused && this.dirty === 'inspection');
            this.watchers.forEach((watcher) => watcher());
            this.dirty = null;
            this.probeStale = true;
            this.mouse.click = -1;
            this.inputs.endFrame();
            if (!this.paused) {
                this.time += delta;
                this.frame++;
            }
            this.events.onFrame?.();
        }

        this.readProbe(now);

        this.frames++;
        const elapsed = now - this.statsAt;
        if (elapsed >= STATS_INTERVAL) {
            this.fps = Math.round((this.frames * 1000) / elapsed);
            this.frames = 0;
            this.statsAt = now;
            this.events.onStats?.({ time: this.time, fps: this.fps, width: this.canvas.width, height: this.canvas.height });
        }
    };

    private resize() {
        const ratio = Math.min(devicePixelRatio, MAX_PIXEL_RATIO) * (this.options.resolution ?? 1);
        const { width, height } = this.options.size ?? { width: Math.round(this.canvas.clientWidth * ratio), height: Math.round(this.canvas.clientHeight * ratio) };
        if (!width || !height) return;
        this.canvas.width = width;
        this.canvas.height = height;
        this.backend.resize(width, height);
        if (!this.touched) this.centerMouse();
        this.dirty = 'all';
        if (!this.latest?.passes.some(({ code }) => SCREEN_SIZE.test(code))) return;
        clearTimeout(this.resizing);
        this.resizing = window.setTimeout(() => this.latest && void this.setProject(this.latest), RESIZE_DELAY);
    }

    /** Until someone presses the canvas, the mouse rests in the middle. */
    private centerMouse() {
        this.touched = false;
        this.mouse.pos = [this.canvas.width / 2, this.canvas.height / 2];
        this.mouse.start = [...this.mouse.pos];
    }

    private listen() {
        const { canvas, mouse, camera } = this;
        const options = { signal: this.abort.signal };
        const at = (event: PointerEvent): [number, number] => {
            const scale = canvas.width / canvas.clientWidth;
            return [event.offsetX * scale, canvas.height - event.offsetY * scale];
        };

        canvas.addEventListener('pointerdown', (event) => {
            canvas.setPointerCapture(event.pointerId);
            // Leaves the code, so the keys reach the shader
            if (this.inputs.usesKeyboard) (document.activeElement as HTMLElement | null)?.blur();
            this.inputs.unblock();
            this.pointer = { id: event.pointerId, x: event.clientX, y: event.clientY };
            this.touched = true;
            mouse.pos = at(event);
            mouse.start = [...mouse.pos];
            mouse.press = mouse.click = event.button;
            this.dirty = 'all';
        }, options);

        canvas.addEventListener('pointermove', (event) => {
            if (this.pointer?.id !== event.pointerId) return;
            mouse.pos = at(event);
            this.orbit(event.clientX - this.pointer.x, event.clientY - this.pointer.y);
            this.pointer.x = event.clientX;
            this.pointer.y = event.clientY;
            this.dirty = 'all';
        }, options);

        const release = (event: PointerEvent) => {
            if (this.pointer?.id !== event.pointerId) return;
            this.pointer = null;
            mouse.press = -1;
            this.dirty = 'all';
        };
        canvas.addEventListener('pointerup', release, options);
        canvas.addEventListener('pointercancel', release, options);

        // Anywhere in the page, unless something else is using them
        const isFree = (event: KeyboardEvent) => this.inputs.usesKeyboard && (event.target === canvas || event.target === document.body);
        window.addEventListener('keydown', (event) => {
            if (!isFree(event) || event.metaKey || event.ctrlKey) return;
            // Space and the arrows would scroll the page
            if (event.keyCode >= 32 && event.keyCode <= 40) event.preventDefault();
            if (event.repeat) return;
            this.inputs.press(event.keyCode);
            this.dirty = 'all';
        }, options);
        window.addEventListener('keyup', (event) => {
            this.inputs.release(event.keyCode);
            if (this.inputs.usesKeyboard) this.dirty = 'all';
        }, options);
        window.addEventListener('blur', () => this.inputs.releaseAll(), options);

        if (this.options.ignoreWheel) return;
        canvas.addEventListener('wheel', (event) => {
            event.preventDefault();
            mouse.scroll -= event.deltaY * 0.001;
            if (this.project && hasCamera(this.project)) camera.zoom(Math.exp(event.deltaY * 0.001));
            this.dirty = 'all';
        }, { ...options, passive: false });
    }
}
