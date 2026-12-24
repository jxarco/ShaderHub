import { hasMesh, outputPass, type Language, type Project } from '@/format/project';
import { OrbitCamera } from './orbit-camera';
import type { Backend, Diagnostic, MouseState } from './types';
import { WebGLBackend } from './webgl/backend';
import { WebGPUBackend } from './webgpu/backend';

export interface EngineStats {
    time: number;
    fps: number;
    width: number;
    height: number;
}

export interface EngineEvents {
    onStats?: (stats: EngineStats) => void;
    onLost?: (reason: string) => void;
}

const MAX_PIXEL_RATIO = 2;
const STATS_INTERVAL = 200;
const MAX_DELTA = 0.25;

/** Runs a project on a canvas: time, input, camera and the frame loop. Knows nothing about the UI. */
export class Engine {
    static async create(canvas: HTMLCanvasElement, language: Language, events: EngineEvents = {}): Promise<Engine> {
        const lost = (reason: string) => events.onLost?.(reason);
        const backend = language === 'wgsl' ? await WebGPUBackend.create(canvas, lost) : WebGLBackend.create(canvas, lost);
        return new Engine(canvas, backend, events);
    }

    private readonly camera = new OrbitCamera();
    private readonly mouse: MouseState = { pos: [0, 0], start: [0, 0], press: -1, click: -1, scroll: 0 };
    private readonly abort = new AbortController();
    private readonly observer: ResizeObserver;
    private project: Project | null = null;
    /** Pass shown instead of the final result. */
    private viewed: string | null = null;
    private request = 0;
    private paused = false;
    /** Draw once more even if paused. */
    private dirty = true;
    private last = performance.now();
    private time = 0;
    private frame = 0;
    private fps = 0;
    private frames = 0;
    private statsAt = performance.now();
    private pointer: { id: number; x: number; y: number } | null = null;

    private constructor(
        private readonly canvas: HTMLCanvasElement,
        private readonly backend: Backend,
        private readonly events: EngineEvents
    ) {
        this.observer = new ResizeObserver(() => this.resize());
        this.observer.observe(canvas);
        this.resize();
        this.listen();
        this.request = requestAnimationFrame(this.tick);
    }

    async setProject(project: Project): Promise<Diagnostic[]> {
        let diagnostics: Diagnostic[];
        try {
            diagnostics = await this.backend.setProject(project);
        } catch (error) {
            // Disposing the engine interrupts any compile still running
            if (this.abort.signal.aborted) return [];
            throw error;
        }
        if (this.abort.signal.aborted) return [];
        this.project = project;
        this.dirty = true;
        return diagnostics;
    }

    setPaused(paused: boolean) {
        this.paused = paused;
    }

    restart() {
        this.time = 0;
        this.frame = 0;
        this.backend.reset();
        this.dirty = true;
    }

    view(passId: string | null) {
        this.viewed = passId;
        this.dirty = true;
    }

    /** Copies a pass, or the final result, to a 2D canvas. */
    capture(target: HTMLCanvasElement, passId?: string) {
        const id = passId ?? this.outputId();
        const context = target.getContext('2d');
        if (!id || !context || !this.canvas.width) return;
        // The canvas can only be read in the same task that draws it
        this.backend.present(id);
        const scale = Math.max(target.width / this.canvas.width, target.height / this.canvas.height);
        const [width, height] = [this.canvas.width * scale, this.canvas.height * scale];
        context.imageSmoothingQuality = 'high';
        context.drawImage(this.canvas, (target.width - width) / 2, (target.height - height) / 2, width, height);
        this.present();
    }

    dispose() {
        this.abort.abort();
        cancelAnimationFrame(this.request);
        this.observer.disconnect();
        this.backend.dispose();
    }

    private outputId() {
        return this.project && (outputPass(this.project)?.id ?? null);
    }

    private present() {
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
            const today = new Date();
            this.backend.render({
                time: this.time,
                timeDelta: delta,
                frame: this.frame,
                refreshRate: this.fps,
                date: [today.getFullYear(), today.getMonth(), today.getDate(), (today.getTime() % 864e5) / 1000],
                mouse: this.mouse,
                scene: this.camera.scene(this.canvas.width / this.canvas.height)
            });
            this.present();
            this.dirty = false;
            this.mouse.click = -1;
            if (!this.paused) {
                this.time += delta;
                this.frame++;
            }
        }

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
        const ratio = Math.min(devicePixelRatio, MAX_PIXEL_RATIO);
        const width = Math.round(this.canvas.clientWidth * ratio);
        const height = Math.round(this.canvas.clientHeight * ratio);
        if (!width || !height) return;
        this.canvas.width = width;
        this.canvas.height = height;
        this.backend.resize(width, height);
        this.dirty = true;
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
            this.pointer = { id: event.pointerId, x: event.clientX, y: event.clientY };
            mouse.pos = at(event);
            mouse.start = [...mouse.pos];
            mouse.press = mouse.click = event.button;
            this.dirty = true;
        }, options);

        canvas.addEventListener('pointermove', (event) => {
            if (this.pointer?.id !== event.pointerId) return;
            mouse.pos = at(event);
            if (this.project && hasMesh(this.project)) {
                const speed = Math.PI / canvas.clientHeight;
                camera.rotate((event.clientX - this.pointer.x) * speed, (event.clientY - this.pointer.y) * speed);
            }
            this.pointer.x = event.clientX;
            this.pointer.y = event.clientY;
            this.dirty = true;
        }, options);

        const release = (event: PointerEvent) => {
            if (this.pointer?.id !== event.pointerId) return;
            this.pointer = null;
            mouse.press = -1;
            this.dirty = true;
        };
        canvas.addEventListener('pointerup', release, options);
        canvas.addEventListener('pointercancel', release, options);

        canvas.addEventListener('wheel', (event) => {
            event.preventDefault();
            mouse.scroll -= event.deltaY * 0.001;
            if (this.project && hasMesh(this.project)) camera.zoom(Math.exp(event.deltaY * 0.001));
            this.dirty = true;
        }, { ...options, passive: false });
    }
}
