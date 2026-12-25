import { DEFAULT_VOLUME_SIZE, isDrawable, MAX_CHANNELS, type Channel, type ModelName, type Pass, type Project, type TextureChannel } from '@/format/project';
import { closestSamples, readFormats, samplesFor, type Samples } from '../antialiasing';
import { dedupe, locate } from '../compose';
import { createGeometry, VERTEX_FLOATS } from '../geometry';
import { CHECKER_CELL, EMPTY_VALUE, INSPECT_MODES, isEmptyValue, recorder, valueTypes, type InspectionRequest, type InspectMode, type ValueType } from '../inspect';
import { inputKey, type InputFrame } from '../inputs';
import { TextureLibrary, type TextureUrl } from '../textures';
import { UnsupportedError, type Backend, type Diagnostic, type FrameState, type InspectionResult } from '../types';
import { isStill, placeSlice, readsChannels } from '../volume';
import { ANY_RECORDER, composeGlsl, composeInspection, FINISH_MESH, parseInfoLog, PRESENT_FRAGMENT, PRESENT_INSPECTION, PRESENT_VERTEX, PRESENT_VOLUME, type GlslSources } from './source';

interface Target {
    texture: WebGLTexture;
    framebuffer: WebGLFramebuffer;
}

/** Where meshes are drawn before their edges are smooth. The passes take turns to use it. */
interface SmoothTarget {
    framebuffer: WebGLFramebuffer;
    buffers: WebGLRenderbuffer[];
    /** The color, with one sample for each pixel. */
    mixed: Target;
}

interface Program {
    program: WebGLProgram;
    location: (name: string) => WebGLUniformLocation | null;
}

interface PassState {
    pass: Pass;
    /** Source of the last compile attempt, to skip passes that did not change. */
    attempted: string;
    diagnostics: Diagnostic[];
    program: Program | null;
    /** A volume whose code gives the same every frame. */
    still: boolean;
    /** Whether that volume already has what its program gives. */
    filled: boolean;
    targets: [Target, Target] | null;
    /** Of each side of those textures, in a volume. */
    size: number;
    /** How much of each pixel the model fills. Only meshes with smooth edges have it. */
    coverage: Target | null;
    /** Index of the last finished texture. */
    front: 0 | 1;
}

interface Mesh {
    array: WebGLVertexArrayObject;
    count: number;
}

interface Inspection {
    passId: string;
    program: Program;
    type: ValueType;
}

const VALUE_TYPES = valueTypes('glsl');

export class WebGLBackend implements Backend {
    static create(canvas: HTMLCanvasElement, onLost: (reason: string) => void, textureUrl: TextureUrl, samples: number): WebGLBackend {
        const gl = canvas.getContext('webgl2', { alpha: false, antialias: false });
        if (!gl) throw new UnsupportedError('This browser cannot run WebGL 2.');
        return new WebGLBackend(gl, onLost, textureUrl, samples);
    }

    private readonly passFormat: GLenum;
    /** Full precision where possible, so what you read is what the shader computed. */
    private readonly inspectionFormat: GLenum | null;
    private readonly presentProgram: Program;
    private readonly finishProgram: Program;
    private readonly volumeProgram: Program;
    private readonly empty: WebGLTexture;
    private readonly emptyVolume: WebGLTexture;
    /** The coverage of the passes that fill the canvas. */
    private readonly full: WebGLTexture;
    /** How many times each pixel of a mesh is drawn, for smooth edges. 0 when it is only once. */
    private samples: number;
    private readonly available: Samples[];
    private smoothTarget: SmoothTarget | null = null;
    private readonly textures: TextureLibrary<WebGLTexture>;
    private readonly inputs = new Map<string, WebGLTexture>();
    /** By filter and wrap. */
    private readonly samplers = new Map<string, WebGLSampler>();
    private readonly fullscreen: WebGLVertexArrayObject;
    private readonly meshes = new Map<ModelName, Mesh>();
    private readonly states = new Map<string, PassState>();
    private readonly removeListener: () => void;
    private order: PassState[] = [];
    private depth: WebGLRenderbuffer | null = null;
    private inspection: Inspection | null = null;
    private inspectionTarget: Target | null = null;
    private inspectionProgram: Program | null = null;
    private width = 0;
    private height = 0;
    /** Which one of the volumes is being shown. */
    private slice = 0.5;

    private constructor(
        private readonly gl: WebGL2RenderingContext,
        onLost: (reason: string) => void,
        textureUrl: TextureUrl,
        samples: number
    ) {
        const lost = () => onLost('The browser stopped this WebGL context.');
        gl.canvas.addEventListener('webglcontextlost', lost);
        this.removeListener = () => gl.canvas.removeEventListener('webglcontextlost', lost);

        const formats = readFormats(gl);
        this.passFormat = formats.pass;
        this.inspectionFormat = formats.float ? gl.RGBA32F : formats.halfFloat ? gl.RGBA16F : null;
        this.fullscreen = gl.createVertexArray();
        const pixel = (value: number) => {
            const texture = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, texture);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4).fill(value));
            return texture;
        };
        this.empty = pixel(0);
        this.full = pixel(255);
        this.emptyVolume = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_3D, this.emptyVolume);
        gl.texStorage3D(gl.TEXTURE_3D, 1, gl.RGBA8, 1, 1, 1);
        this.available = samplesFor(gl, [this.passFormat, gl.R8, gl.DEPTH_COMPONENT24]);
        this.samples = closestSamples(samples, this.available);

        this.textures = new TextureLibrary(textureUrl, { image: (bitmap, linear) => this.uploadImage(bitmap, linear), cubemap: (faces) => this.uploadCubemap(faces) });

        const copyWith = (fragment: string) => {
            const program = this.link(PRESENT_VERTEX, fragment);
            if (!('program' in program)) throw new UnsupportedError(program.linkLog || 'WebGL could not start.');
            return program;
        };
        this.presentProgram = copyWith(PRESENT_FRAGMENT);
        this.finishProgram = copyWith(FINISH_MESH);
        this.volumeProgram = copyWith(PRESENT_VOLUME);
    }

    async setProject(project: Project, onCompiled: () => void): Promise<Diagnostic[]> {
        const common = project.passes.find((pass) => pass.type === 'common');
        const passes = project.passes.filter((pass) => isDrawable(pass) && pass.type !== 'compute');
        const impossible = project.passes.filter(({ type }) => type === 'compute').map(({ id }) => ({ passId: id, line: 1, column: 1, message: 'Compute passes only run in WGSL: WebGL does not have them' }));

        for (const [id, state] of this.states) {
            if (passes.some((pass) => pass.id === id)) continue;
            this.release(state);
            if (state.program) this.gl.deleteProgram(state.program.program);
            this.states.delete(id);
        }

        this.order = passes.map((pass) => {
            let state = this.states.get(pass.id);
            if (!state) {
                state = { pass, attempted: '', diagnostics: [], program: null, still: false, filled: false, targets: null, size: 0, coverage: null, front: 0 };
                this.states.set(pass.id, state);
                this.allocate(state);
            }
            state.pass = pass;
            state.filled = false;
            return state;
        });

        for (const state of this.order) {
            const sources = composeGlsl(state.pass, common);
            if (sources.fragment.code === state.attempted) continue;
            state.attempted = sources.fragment.code;
            const result = this.compile(state.pass, sources);
            state.diagnostics = result.diagnostics;
            if (result.program) {
                if (state.program) this.gl.deleteProgram(state.program.program);
                state.program = result.program;
                state.still = isStill(state.pass, common);
                // A new size waits for code that works with it
                const { type, size = DEFAULT_VOLUME_SIZE } = state.pass;
                if (type === 'volume' && size !== state.size) this.allocate(state, size);
            }
        }
        const compiled = this.order.flatMap((state) => state.diagnostics);
        onCompiled();
        return dedupe([...impossible, ...compiled, ...(await this.textures.load(passes))]);
    }

    setValues(project: Project) {
        for (const { id, uniforms } of project.passes) {
            const state = this.states.get(id);
            if (state) Object.assign(state, { pass: { ...state.pass, uniforms }, filled: false });
        }
    }

    private uploadImage(bitmap: ImageBitmap, linear: boolean): WebGLTexture {
        const { gl } = this;
        const texture = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texImage2D(gl.TEXTURE_2D, 0, linear ? gl.SRGB8_ALPHA8 : gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
        gl.generateMipmap(gl.TEXTURE_2D);
        return texture;
    }

    private uploadCubemap(faces: ImageBitmap[]): WebGLTexture {
        const { gl } = this;
        const texture = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_CUBE_MAP, texture);
        faces.forEach((face, i) => gl.texImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, face));
        gl.generateMipmap(gl.TEXTURE_CUBE_MAP);
        gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.bindTexture(gl.TEXTURE_CUBE_MAP, null);
        return texture;
    }

    setInput(key: string, { width, height, source }: InputFrame) {
        const { gl } = this;
        const texture = this.inputs.get(key) ?? gl.createTexture();
        this.inputs.set(key, texture);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        if (source instanceof HTMLVideoElement) {
            gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, source);
            gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        } else {
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, source);
        }
        for (const edge of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, edge, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    }

    private sampler(filter: TextureChannel['filter'], wrap: TextureChannel['wrap']): WebGLSampler {
        const key = `${filter} ${wrap}`;
        let sampler = this.samplers.get(key);
        if (!sampler) {
            const { gl } = this;
            sampler = gl.createSampler();
            const edge = wrap === 'repeat' ? gl.REPEAT : gl.CLAMP_TO_EDGE;
            gl.samplerParameteri(sampler, gl.TEXTURE_MAG_FILTER, filter === 'nearest' ? gl.NEAREST : gl.LINEAR);
            gl.samplerParameteri(sampler, gl.TEXTURE_MIN_FILTER, { nearest: gl.NEAREST, linear: gl.LINEAR, mipmap: gl.LINEAR_MIPMAP_LINEAR }[filter]);
            for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.samplerParameteri(sampler, side, edge);
            this.samplers.set(key, sampler);
        }
        return sampler;
    }

    private samplerOf(channel: Channel): WebGLSampler | null {
        if (channel?.kind === 'texture') return this.sampler(channel.filter, channel.wrap);
        // There is no time to make the mipmaps of a video
        if (channel?.kind === 'video') return this.sampler(channel.filter === 'mipmap' ? 'linear' : channel.filter, channel.wrap);
        // The other passes always have the one of their texture
        return channel?.kind === 'pass' && this.finished(channel.passId, true) ? this.sampler(channel.filter ?? 'linear', channel.wrap ?? 'clamp') : null;
    }

    private compile(pass: Pass, sources: GlslSources): { program: Program | null; diagnostics: Diagnostic[] } {
        const result = this.link(sources.vertex.code, sources.fragment.code);
        if ('program' in result) return { program: result, diagnostics: [] };
        const read = (log: string, source: GlslSources['vertex']) => parseInfoLog(log).map(({ line, message }) => locate(source, pass.id, line, 1, message));
        const diagnostics = dedupe([...read(result.fragmentLog, sources.fragment), ...read(result.vertexLog, sources.vertex)]);
        if (!diagnostics.length) diagnostics.push({ passId: pass.id, line: 1, column: 1, message: result.linkLog || 'The program could not be linked.' });
        return { program: null, diagnostics };
    }

    private link(vertexCode: string, fragmentCode: string): Program | { vertexLog: string; fragmentLog: string; linkLog: string } {
        const { gl } = this;
        const compile = (type: GLenum, code: string) => {
            const shader = gl.createShader(type)!;
            gl.shaderSource(shader, code);
            gl.compileShader(shader);
            return shader;
        };
        const vertex = compile(gl.VERTEX_SHADER, vertexCode);
        const fragment = compile(gl.FRAGMENT_SHADER, fragmentCode);
        const program = gl.createProgram();
        gl.attachShader(program, vertex);
        gl.attachShader(program, fragment);
        gl.linkProgram(program);

        const log = (shader: WebGLShader) => (gl.getShaderParameter(shader, gl.COMPILE_STATUS) ? '' : (gl.getShaderInfoLog(shader) ?? ''));
        const linked = gl.getProgramParameter(program, gl.LINK_STATUS) as boolean;
        const logs = linked ? null : { vertexLog: log(vertex), fragmentLog: log(fragment), linkLog: gl.getProgramInfoLog(program) ?? '' };
        gl.deleteShader(vertex);
        gl.deleteShader(fragment);
        if (logs) {
            gl.deleteProgram(program);
            return logs;
        }

        const locations = new Map<string, WebGLUniformLocation | null>();
        const location = (name: string) => {
            if (!locations.has(name)) locations.set(name, gl.getUniformLocation(program, name));
            return locations.get(name)!;
        };
        return { program, location };
    }

    private release(state: PassState) {
        state.targets?.forEach((target) => this.releaseTarget(target));
        if (state.coverage) this.releaseTarget(state.coverage);
        state.targets = state.coverage = null;
    }

    private releaseTarget({ texture, framebuffer }: Target) {
        this.gl.deleteTexture(texture);
        this.gl.deleteFramebuffer(framebuffer);
    }

    private allocate(state: PassState, size = state.size || (state.pass.size ?? DEFAULT_VOLUME_SIZE)) {
        this.release(state);
        state.filled = false;
        if (state.pass.type === 'volume') {
            state.size = size;
            state.targets = [this.createVolume(size), this.createVolume(size)];
            return;
        }
        if (!this.width || !this.height) return;
        state.targets = [this.createTarget(this.passFormat), this.createTarget(this.passFormat)];
    }

    /** Empty until the first frame. Each layer takes its turn in the framebuffer. */
    private createVolume(size: number): Target {
        const { gl } = this;
        const texture = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_3D, texture);
        gl.texStorage3D(gl.TEXTURE_3D, 1, this.passFormat, size, size, size);
        return { texture, framebuffer: gl.createFramebuffer() };
    }

    private createSmoothTarget(): SmoothTarget {
        const { gl } = this;
        const mixed = this.createTarget(this.passFormat);
        const framebuffer = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        const buffers = ([[gl.COLOR_ATTACHMENT0, this.passFormat], [gl.COLOR_ATTACHMENT1, gl.R8], [gl.DEPTH_ATTACHMENT, gl.DEPTH_COMPONENT24]] as const).map(([attachment, format]) => {
            const buffer = gl.createRenderbuffer();
            gl.bindRenderbuffer(gl.RENDERBUFFER, buffer);
            gl.renderbufferStorageMultisample(gl.RENDERBUFFER, this.samples, format, this.width, this.height);
            gl.framebufferRenderbuffer(gl.FRAMEBUFFER, attachment, gl.RENDERBUFFER, buffer);
            return buffer;
        });
        gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
        return { framebuffer, buffers, mixed };
    }

    setSamples(samples: number) {
        this.samples = closestSamples(samples, this.available);
        this.releaseSmoothTarget();
        for (const state of this.order) {
            if (state.coverage) this.releaseTarget(state.coverage);
            state.coverage = null;
        }
    }

    private releaseSmoothTarget() {
        if (!this.smoothTarget) return;
        const { framebuffer, buffers, mixed } = this.smoothTarget;
        this.gl.deleteFramebuffer(framebuffer);
        for (const buffer of buffers) this.gl.deleteRenderbuffer(buffer);
        this.releaseTarget(mixed);
        this.smoothTarget = null;
    }

    private createTarget(format: GLenum): Target {
        const { gl } = this;
        // Full floats cannot be filtered everywhere
        const filter = format === gl.RGBA32F ? gl.NEAREST : gl.LINEAR;
        const texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texStorage2D(gl.TEXTURE_2D, 1, format, this.width, this.height);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        const framebuffer = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.depth);
        return { texture, framebuffer };
    }

    resize(width: number, height: number) {
        if (width === this.width && height === this.height) return;
        const { gl } = this;
        this.width = width;
        this.height = height;
        gl.deleteRenderbuffer(this.depth);
        this.depth = gl.createRenderbuffer();
        gl.bindRenderbuffer(gl.RENDERBUFFER, this.depth);
        gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);
        this.releaseSmoothTarget();
        // A volume has its own size, and what it holds is still good
        for (const state of this.order) if (state.pass.type !== 'volume') this.allocate(state);
        this.releaseInspectionTarget();
        if (this.inspection) this.allocateInspectionTarget();
    }

    reset() {
        // New textures start cleared
        this.order.forEach((state) => this.allocate(state));
    }

    private mesh(model: ModelName): Mesh {
        let mesh = this.meshes.get(model);
        if (!mesh) {
            const { gl } = this;
            const { vertices, indices } = createGeometry(model);
            const array = gl.createVertexArray();
            gl.bindVertexArray(array);
            gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
            gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
            gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
            gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
            [[3, 0], [3, 12], [2, 24], [4, 32]].forEach(([size, offset], i) => {
                gl.enableVertexAttribArray(i);
                gl.vertexAttribPointer(i, size, gl.FLOAT, false, VERTEX_FLOATS * 4, offset);
            });
            mesh = { array, count: indices.length };
            this.meshes.set(model, mesh);
        }
        return mesh;
    }

    async inspect(request: InspectionRequest | null): Promise<InspectionResult> {
        if (!request || this.inspectionFormat === null) {
            this.stopInspection();
            return 'unsupported';
        }
        const { stage } = request;
        const accepts = (code: { vertex: string; fragment: string }) => this.compiles(stage === 'vertex' ? this.gl.VERTEX_SHADER : this.gl.FRAGMENT_SHADER, code[stage]);
        const variant = request.variants.find((variant) => accepts(composeInspection(variant(ANY_RECORDER), stage)));
        if (!variant) {
            const { pass, common } = request.original;
            if (!('program' in this.discardable(composeGlsl(pass, common)))) return 'broken';
            this.stopInspection();
            return 'unsupported';
        }
        // The last type is the best guess: it rarely changes while you type
        const last = this.inspection?.type;
        const types = last ? [last, ...VALUE_TYPES.filter((type) => type !== last)] : VALUE_TYPES;
        for (const type of types) {
            const code = composeInspection(variant(recorder(type)), stage);
            if (!accepts(code)) continue;
            const program = this.link(code.vertex, code.fragment);
            // The other stage can still fail, when it is the broken one
            if (!('program' in program)) return 'broken';
            if (this.inspection) this.gl.deleteProgram(this.inspection.program.program);
            this.inspection = { passId: request.passId, program, type };
            if (!this.inspectionTarget) this.allocateInspectionTarget();
            return type;
        }
        this.stopInspection();
        return 'unsupported';
    }

    /** Whether a program links, without keeping it. */
    private discardable({ vertex, fragment }: GlslSources) {
        const result = this.link(vertex.code, fragment.code);
        if ('program' in result) this.gl.deleteProgram(result.program);
        return result;
    }

    private compiles(type: GLenum, code: string): boolean {
        const shader = this.gl.createShader(type)!;
        this.gl.shaderSource(shader, code);
        this.gl.compileShader(shader);
        const compiled = this.gl.getShaderParameter(shader, this.gl.COMPILE_STATUS) as boolean;
        this.gl.deleteShader(shader);
        return compiled;
    }

    private stopInspection() {
        if (this.inspection) this.gl.deleteProgram(this.inspection.program.program);
        this.inspection = null;
        this.releaseInspectionTarget();
    }

    private allocateInspectionTarget() {
        if (this.width && this.height && this.inspectionFormat !== null) this.inspectionTarget = this.createTarget(this.inspectionFormat);
    }

    private releaseInspectionTarget() {
        if (this.inspectionTarget) this.releaseTarget(this.inspectionTarget);
        this.inspectionTarget = null;
    }

    render(frame: FrameState, onlyInspection: boolean) {
        this.slice = frame.slice;
        this.gl.viewport(0, 0, this.width, this.height);
        for (const state of this.order) {
            const { pass, program, targets } = state;
            // Before the pass finishes, so both read the same channels
            if (this.inspection?.passId === pass.id && this.inspectionTarget) this.draw(pass, this.inspection.program, this.inspectionTarget, frame, EMPTY_VALUE);
            if (onlyInspection || !program || !targets || (state.still && state.filled && !readsChannels(pass))) continue;
            state.filled = true;
            const back = state.front === 0 ? 1 : 0;
            if (pass.type === 'volume') {
                this.fill(state, program, targets[back], frame);
            } else if (pass.type === 'mesh' && this.samples) {
                state.coverage ??= this.createTarget(this.gl.R8);
                this.smoothTarget ??= this.createSmoothTarget();
                this.draw(pass, program, this.smoothTarget, frame, 0);
                this.finish(this.smoothTarget, state.coverage, targets[back]);
            } else {
                this.draw(pass, program, targets[back], frame, 0);
            }
            state.front = back;
        }
    }

    /** From several samples for each pixel to one, with clean edges. */
    private finish({ framebuffer, mixed }: SmoothTarget, coverage: Target, target: Target) {
        const { gl, width, height } = this;
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, framebuffer);
        [mixed, coverage].forEach((resolved, i) => {
            gl.readBuffer(gl.COLOR_ATTACHMENT0 + i);
            gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, resolved.framebuffer);
            gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, gl.COLOR_BUFFER_BIT, gl.NEAREST);
        });
        gl.invalidateFramebuffer(gl.READ_FRAMEBUFFER, [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.DEPTH_ATTACHMENT]);
        gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
        this.copy(this.finishProgram, mixed.texture, coverage.texture);
    }

    private draw(pass: Pass, program: Program, target: Pick<Target, 'framebuffer'>, frame: FrameState, clear: number) {
        const { gl } = this;
        gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
        gl.clearColor(clear, clear, clear, clear);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        this.prepare(pass, program, frame);
        if (pass.type === 'mesh') {
            const mesh = this.mesh(pass.model ?? 'torus');
            gl.enable(gl.DEPTH_TEST);
            gl.bindVertexArray(mesh.array);
            gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_INT, 0);
        } else {
            gl.disable(gl.DEPTH_TEST);
            gl.bindVertexArray(this.fullscreen);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
    }

    private fill({ pass, size }: PassState, program: Program, { texture, framebuffer }: Target, frame: FrameState) {
        const { gl } = this;
        this.prepare(pass, program, frame);
        gl.disable(gl.DEPTH_TEST);
        gl.bindVertexArray(this.fullscreen);
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        gl.viewport(0, 0, size, size);
        for (let layer = 0; layer < size; layer++) {
            gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, texture, 0, layer);
            gl.uniform1i(program.location('layer_'), layer);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
        gl.viewport(0, 0, this.width, this.height);
    }

    /** Gives a program everything that its code can read. */
    private prepare(pass: Pass, program: Program, frame: FrameState) {
        const { gl } = this;
        gl.useProgram(program.program);
        this.setUniforms(program, frame);
        for (const { name, type, value } of pass.uniforms ?? []) {
            const location = program.location(name);
            if (type === 'int' || type === 'bool') gl.uniform1i(location, value[0]);
            else if (value.length === 1) gl.uniform1fv(location, value);
            else if (value.length === 2) gl.uniform2fv(location, value);
            else if (value.length === 3) gl.uniform3fv(location, value);
            else gl.uniform4fv(location, value);
        }
        for (let i = 0; i < MAX_CHANNELS; i++) {
            const channel = pass.channels[i] ?? null;
            gl.activeTexture(gl.TEXTURE0 + i);
            gl.bindTexture(gl.TEXTURE_2D, this.source(channel) ?? this.empty);
            gl.bindTexture(gl.TEXTURE_CUBE_MAP, channel?.kind === 'cubemap' ? (this.textures.get(channel) ?? null) : null);
            gl.bindTexture(gl.TEXTURE_3D, (channel?.kind === 'pass' && this.finished(channel.passId, true)) || this.emptyVolume);
            gl.bindSampler(i, this.samplerOf(channel));
            gl.uniform1i(program.location(`iChannel${i}`), i);
        }
    }

    private setUniforms({ location }: Program, { time, timeDelta, frame, refreshRate, date, mouse, scene, slice }: FrameState) {
        const { gl } = this;
        gl.uniform3fv(location('slice_'), placeSlice(this.width, this.height, slice));
        gl.uniform1f(location('iTime'), time);
        gl.uniform1f(location('iTimeDelta'), timeDelta);
        gl.uniform1i(location('iFrame'), frame);
        gl.uniform1i(location('iRefreshRate'), refreshRate);
        gl.uniform2f(location('iResolution'), this.width, this.height);
        gl.uniform4fv(location('iDate'), date);
        gl.uniform2fv(location('iMouse.pos'), mouse.pos);
        gl.uniform2fv(location('iMouse.start'), mouse.start);
        gl.uniform2f(location('iMouse.delta'), mouse.start[0] - mouse.pos[0], mouse.start[1] - mouse.pos[1]);
        gl.uniform1f(location('iMouse.press'), mouse.press);
        gl.uniform1f(location('iMouse.click'), mouse.click);
        gl.uniform1f(location('iMouse.scroll'), mouse.scroll);
        gl.uniformMatrix4fv(location('iScene.model'), false, scene.model);
        gl.uniformMatrix4fv(location('iScene.view'), false, scene.view);
        gl.uniformMatrix4fv(location('iScene.projection'), false, scene.projection);
        gl.uniformMatrix4fv(location('iScene.viewProjection'), false, scene.viewProjection);
        gl.uniform3fv(location('iScene.cameraPos'), scene.cameraPos);
    }

    /** What a channel reads right now. */
    private source(channel: Channel): WebGLTexture | undefined {
        if (!channel || channel.kind === 'cubemap') return undefined;
        if (channel.kind === 'texture') return this.textures.get(channel);
        return channel.kind === 'pass' ? this.finished(channel.passId) : this.inputs.get(inputKey(channel));
    }

    private finished(passId: string, volume = false): WebGLTexture | undefined {
        const state = this.states.get(passId);
        return (state?.pass.type === 'volume') === volume ? state?.targets?.[state.front].texture : undefined;
    }

    present(passId: string) {
        const volume = this.finished(passId, true);
        if (volume) return this.presentVolume(volume);
        this.presentWith(this.presentProgram, this.finished(passId) ?? this.empty, this.states.get(passId)?.coverage?.texture);
    }

    private presentVolume(volume: WebGLTexture) {
        const { gl, volumeProgram: program } = this;
        gl.useProgram(program.program);
        gl.uniform3fv(program.location('slice_'), placeSlice(this.width, this.height, this.slice));
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_3D, volume);
        // The picture is only there because the other programs need one
        this.presentWith(program, this.empty);
    }

    presentInspection(mode: InspectMode) {
        if (!this.inspection || !this.inspectionTarget) return;
        if (!this.inspectionProgram) {
            const program = this.link(PRESENT_VERTEX, PRESENT_INSPECTION);
            if (!('program' in program)) return;
            this.inspectionProgram = program;
        }
        const { gl, inspectionProgram: program } = this;
        gl.useProgram(program.program);
        gl.uniform1i(program.location('mode'), INSPECT_MODES.indexOf(mode));
        gl.uniform1i(program.location('components'), this.inspection.type.components);
        gl.uniform1f(program.location('cellSize'), CHECKER_CELL * devicePixelRatio);
        this.presentWith(program, this.inspectionTarget.texture);
    }

    private presentWith(program: Program, texture: WebGLTexture, coverage?: WebGLTexture) {
        const { gl } = this;
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
        this.copy(program, texture, coverage ?? this.full);
    }

    /** Fills the framebuffer with what a program makes of a texture. */
    private copy({ program, location }: Program, texture: WebGLTexture, coverage: WebGLTexture) {
        const { gl } = this;
        gl.disable(gl.DEPTH_TEST);
        gl.useProgram(program);
        [texture, coverage].forEach((each, i) => {
            gl.activeTexture(gl.TEXTURE0 + i);
            gl.bindTexture(gl.TEXTURE_2D, each);
            gl.bindSampler(i, null);
        });
        gl.uniform1i(location('source'), 0);
        gl.uniform1i(location('coverage'), 1);
        gl.bindVertexArray(this.fullscreen);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    async readInspection(x: number, y: number): Promise<number[] | null> {
        const { gl, inspectionTarget } = this;
        if (!inspectionTarget) return null;
        const values = new Float32Array(4);
        gl.bindFramebuffer(gl.FRAMEBUFFER, inspectionTarget.framebuffer);
        gl.readPixels(x, y, 1, 1, gl.RGBA, gl.FLOAT, values);
        return isEmptyValue(values) ? null : Array.from(values);
    }

    /** Losing the context frees everything it owns. The canvas cannot be used again. */
    dispose() {
        this.removeListener();
        this.gl.getExtension('WEBGL_lose_context')?.loseContext();
        this.order = [];
        this.states.clear();
        this.textures.close();
    }
}
