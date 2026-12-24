import { isDrawable, type ModelName, type Pass, type Project } from '@/format/project';
import { dedupe, locate } from '../compose';
import { createGeometry, VERTEX_FLOATS } from '../geometry';
import { UnsupportedError, type Backend, type Diagnostic, type FrameState } from '../types';
import { composeGlsl, parseInfoLog, PRESENT_FRAGMENT, PRESENT_VERTEX, type GlslSources } from './source';

interface Target {
    texture: WebGLTexture;
    framebuffer: WebGLFramebuffer;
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
    targets: [Target, Target] | null;
    /** Index of the last finished texture. */
    front: 0 | 1;
}

interface Mesh {
    array: WebGLVertexArrayObject;
    count: number;
}

export class WebGLBackend implements Backend {
    static create(canvas: HTMLCanvasElement, onLost: (reason: string) => void): WebGLBackend {
        const gl = canvas.getContext('webgl2', { alpha: false, antialias: false });
        if (!gl) throw new UnsupportedError('This browser cannot run WebGL 2.');
        return new WebGLBackend(gl, onLost);
    }

    /** Half floats where the browser can draw to them, so values are not clamped between passes. */
    private readonly halfFloat: boolean;
    private readonly presentProgram: Program;
    private readonly empty: WebGLTexture;
    private readonly fullscreen: WebGLVertexArrayObject;
    private readonly meshes = new Map<ModelName, Mesh>();
    private readonly states = new Map<string, PassState>();
    private readonly removeListener: () => void;
    private order: PassState[] = [];
    private depth: WebGLRenderbuffer | null = null;
    private width = 0;
    private height = 0;

    private constructor(
        private readonly gl: WebGL2RenderingContext,
        onLost: (reason: string) => void
    ) {
        const lost = () => onLost('The browser stopped this WebGL context.');
        gl.canvas.addEventListener('webglcontextlost', lost);
        this.removeListener = () => gl.canvas.removeEventListener('webglcontextlost', lost);

        this.halfFloat = Boolean(gl.getExtension('EXT_color_buffer_float') ?? gl.getExtension('EXT_color_buffer_half_float'));
        this.fullscreen = gl.createVertexArray();
        this.empty = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, this.empty);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));

        const present = this.link(PRESENT_VERTEX, PRESENT_FRAGMENT);
        if (!('program' in present)) throw new UnsupportedError(present.linkLog || 'WebGL could not start.');
        this.presentProgram = present;
    }

    async setProject(project: Project): Promise<Diagnostic[]> {
        const common = project.passes.find((pass) => pass.type === 'common');
        const passes = project.passes.filter(isDrawable);

        for (const [id, state] of this.states) {
            if (passes.some((pass) => pass.id === id)) continue;
            this.release(state);
            if (state.program) this.gl.deleteProgram(state.program.program);
            this.states.delete(id);
        }

        this.order = passes.map((pass) => {
            let state = this.states.get(pass.id);
            if (!state) {
                state = { pass, attempted: '', diagnostics: [], program: null, targets: null, front: 0 };
                this.states.set(pass.id, state);
                this.allocate(state);
            }
            state.pass = pass;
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
            }
        }
        return dedupe(this.order.flatMap((state) => state.diagnostics));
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
        state.targets?.forEach(({ texture, framebuffer }) => {
            this.gl.deleteTexture(texture);
            this.gl.deleteFramebuffer(framebuffer);
        });
        state.targets = null;
    }

    private allocate(state: PassState) {
        this.release(state);
        if (this.width && this.height) state.targets = [this.createTarget(), this.createTarget()];
    }

    private createTarget(): Target {
        const { gl } = this;
        const texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texStorage2D(gl.TEXTURE_2D, 1, this.halfFloat ? gl.RGBA16F : gl.RGBA8, this.width, this.height);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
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
        this.order.forEach((state) => this.allocate(state));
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
            [[3, 0], [3, 12], [2, 24]].forEach(([size, offset], i) => {
                gl.enableVertexAttribArray(i);
                gl.vertexAttribPointer(i, size, gl.FLOAT, false, VERTEX_FLOATS * 4, offset);
            });
            mesh = { array, count: indices.length };
            this.meshes.set(model, mesh);
        }
        return mesh;
    }

    render(frame: FrameState) {
        const { gl } = this;
        gl.viewport(0, 0, this.width, this.height);

        for (const state of this.order) {
            const { pass, program, targets } = state;
            if (!program || !targets) continue;
            const back = state.front === 0 ? 1 : 0;
            gl.bindFramebuffer(gl.FRAMEBUFFER, targets[back].framebuffer);
            gl.clearColor(0, 0, 0, 0);
            gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
            gl.useProgram(program.program);
            this.setUniforms(program, frame);
            for (let i = 0; i < pass.channels.length; i++) {
                gl.activeTexture(gl.TEXTURE0 + i);
                gl.bindTexture(gl.TEXTURE_2D, this.finished(pass.channels[i]?.passId) ?? this.empty);
                gl.uniform1i(program.location(`iChannel${i}`), i);
            }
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
            state.front = back;
        }
    }

    private setUniforms({ location }: Program, { time, timeDelta, frame, refreshRate, date, mouse, scene }: FrameState) {
        const { gl } = this;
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

    private finished(passId: string | undefined): WebGLTexture | undefined {
        const state = passId ? this.states.get(passId) : undefined;
        return state?.targets?.[state.front].texture;
    }

    present(passId: string) {
        const { gl } = this;
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
        gl.disable(gl.DEPTH_TEST);
        gl.useProgram(this.presentProgram.program);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.finished(passId) ?? this.empty);
        gl.uniform1i(this.presentProgram.location('source'), 0);
        gl.bindVertexArray(this.fullscreen);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    /** Losing the context frees everything it owns. The canvas cannot be used again. */
    dispose() {
        this.removeListener();
        this.gl.getExtension('WEBGL_lose_context')?.loseContext();
        this.order = [];
        this.states.clear();
    }
}
