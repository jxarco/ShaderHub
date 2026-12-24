/** How many times each pixel of a mesh can be drawn, for smooth edges. 0 is once, with no smoothing. */
export const SAMPLE_COUNTS = [0, 2, 4, 8] as const;
export type Samples = (typeof SAMPLE_COUNTS)[number];
export const DEFAULT_SAMPLES: Samples = 4;

/** The counts that work for every one of these formats. */
export function samplesFor(gl: WebGL2RenderingContext, formats: GLenum[]): Samples[] {
    const lists = formats.map((format) => Array.from((gl.getInternalformatParameter(gl.RENDERBUFFER, format, gl.SAMPLES) as Int32Array | null) ?? []));
    return SAMPLE_COUNTS.filter((count) => count > 0 && lists.every((list) => list.includes(count)));
}

/** What a device does when it is asked for a count that it may not have: the one below, or its first one. */
export const closestSamples = (wanted: number, available: readonly Samples[]): Samples => (wanted > 0 ? (available.findLast((count) => count <= wanted) ?? available[0] ?? 0) : 0);

/** WebGPU has no other choice. */
export const WEBGPU_SAMPLES: Samples[] = [4];

/** Half floats where the browser can draw to them, so values are not clamped between passes. */
export function readFormats(gl: WebGL2RenderingContext) {
    const float = Boolean(gl.getExtension('EXT_color_buffer_float'));
    const halfFloat = float || Boolean(gl.getExtension('EXT_color_buffer_half_float'));
    return { float, halfFloat, pass: halfFloat ? gl.RGBA16F : gl.RGBA8 };
}

/** What this device can do with GLSL. */
export function webglSamples(): Samples[] {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) return [];
    const samples = samplesFor(gl, [readFormats(gl).pass, gl.R8, gl.DEPTH_COMPONENT24]);
    // Browsers only allow a few of these at a time
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return samples;
}
