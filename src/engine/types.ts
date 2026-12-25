import type { Project } from '@/format/project';
import type { InputFrame } from './inputs';
import type { InspectionRequest, InspectMode, ValueType } from './inspect';

export interface Diagnostic {
    passId: string;
    /** 1-based, relative to the code of the pass. */
    line: number;
    /** 1-based. */
    column: number;
    message: string;
}

export interface MouseState {
    /** Pixels, with the origin at the bottom left. */
    pos: [number, number];
    start: [number, number];
    /** Button held down, or -1. */
    press: number;
    /** Button pressed this frame, or -1. */
    click: number;
    scroll: number;
}

export interface SceneState {
    model: Float32Array;
    view: Float32Array;
    projection: Float32Array;
    viewProjection: Float32Array;
    cameraPos: Float32Array;
}

export interface FrameState {
    time: number;
    timeDelta: number;
    frame: number;
    refreshRate: number;
    /** Year, month (from 0), day, seconds since midnight UTC. */
    date: [number, number, number, number];
    mouse: MouseState;
    scene: SceneState;
    /** Which slice of the volumes to show, from 0 to 1. */
    slice: number;
}

/**
 * What a graphics API has to provide. Both backends follow the same rules:
 * - Every pass draws into its own texture, whose first row is the bottom of the image.
 * - Each pass has two textures. It reads the last finished one and writes the other, so a pass
 *   that reads itself, or a later pass, gets the previous frame.
 * - `present` copies one of those textures to the canvas.
 */
export interface Backend {
    /** Compiles what changed. A pass that fails keeps drawing its last working version. `onCompiled` comes before waiting for its images. */
    setProject(project: Project, onCompiled: () => void): Promise<Diagnostic[]>;
    /** Takes the uniforms of a project without compiling anything. */
    setValues(project: Project): void;
    resize(width: number, height: number): void;
    /** How many times to draw each pixel of a mesh from now on. It may need the project again. */
    setSamples(samples: number): void;
    /** What an input shows from now on: the keyboard, a sound or a video. */
    setInput(key: string, frame: InputFrame): void;
    /** Clears every pass texture, and the memory of the compute passes. */
    reset(): void;
    /** With `onlyInspection`, passes stay as they are. */
    render(frame: FrameState, onlyInspection: boolean): void;
    present(passId: string): void;
    /** Starts recording a value while its pass runs, without changing that pass. Null stops. */
    inspect(request: InspectionRequest | null): Promise<InspectionResult>;
    presentInspection(mode: InspectMode): void;
    /** Reads a pixel, from the bottom left. Null where nothing was recorded. */
    readInspection(x: number, y: number): Promise<number[] | null>;
    /** The canvas cannot be reused afterwards. */
    dispose(): void;
}

/**
 * - broken: the code does not compile, even without the inspection.
 * - unsupported: it does, so the expression is something that cannot be recorded, such as a matrix.
 */
export type InspectionResult = ValueType | 'broken' | 'unsupported';

export class UnsupportedError extends Error {}
