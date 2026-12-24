import type { Project } from '@/format/project';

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
}

/**
 * What a graphics API has to provide. Both backends follow the same rules:
 * - Every pass draws into its own texture, whose first row is the bottom of the image.
 * - Each pass has two textures. It reads the last finished one and writes the other, so a pass
 *   that reads itself, or a later pass, gets the previous frame.
 * - `present` copies one of those textures to the canvas.
 */
export interface Backend {
    /** Compiles what changed. A pass that fails keeps drawing its last working version. */
    setProject(project: Project): Promise<Diagnostic[]>;
    resize(width: number, height: number): void;
    /** Clears every pass texture. */
    reset(): void;
    render(frame: FrameState): void;
    present(passId: string): void;
    /** The canvas cannot be reused afterwards. */
    dispose(): void;
}

export class UnsupportedError extends Error {}
