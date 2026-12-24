import { isDrawable, type ModelName, type Pass, type Project } from '@/format/project';
import { dedupe, locate, type ComposedSource } from '../compose';
import { createGeometry, VERTEX_FLOATS } from '../geometry';
import { UnsupportedError, type Backend, type Diagnostic, type FrameState } from '../types';
import { CHANNELS, composeWgsl, FIRST_CHANNEL, FIRST_SAMPLER, PRESENT, SAMPLERS, UNIFORM_SLOT, UNIFORMS } from './source';

const PASS_FORMAT: GPUTextureFormat = 'rgba16float';
const DEPTH_FORMAT: GPUTextureFormat = 'depth24plus';

interface PassState {
    pass: Pass;
    /** Source of the last compile attempt, to skip passes that did not change. */
    attempted: string;
    diagnostics: Diagnostic[];
    pipeline: GPURenderPipeline | null;
    targets: [GPUTexture, GPUTexture] | null;
    views: [GPUTextureView, GPUTextureView] | null;
    /** Index of the last finished texture. */
    front: 0 | 1;
}

interface MeshBuffers {
    vertices: GPUBuffer;
    indices: GPUBuffer;
    count: number;
}

export class WebGPUBackend implements Backend {
    static async create(canvas: HTMLCanvasElement, onLost: (reason: string) => void): Promise<WebGPUBackend> {
        const adapter = (await navigator.gpu?.requestAdapter()) ?? (await navigator.gpu?.requestAdapter({ featureLevel: 'compatibility' }));
        const context = adapter && canvas.getContext('webgpu');
        if (!adapter || !context) throw new UnsupportedError('This browser cannot run WebGPU.');
        const device = await adapter.requestDevice();
        void device.lost.then(({ reason, message }) => {
            if (reason !== 'destroyed') onLost(message);
        });
        return new WebGPUBackend(device, context);
    }

    private readonly format = navigator.gpu.getPreferredCanvasFormat();
    private readonly layout: GPUBindGroupLayout;
    private readonly pipelineLayout: GPUPipelineLayout;
    private readonly presentPipeline: GPURenderPipeline;
    private readonly uniforms: GPUBuffer;
    private readonly uniformData = new ArrayBuffer(UNIFORM_SLOT * (UNIFORMS.length + 1));
    private readonly samplers: GPUSampler[];
    private readonly empty: GPUTextureView;
    private readonly meshes = new Map<ModelName, MeshBuffers>();
    private readonly states = new Map<string, PassState>();
    private order: PassState[] = [];
    private depth: GPUTexture | null = null;
    private width = 0;
    private height = 0;
    /** Rises with every setProject, so a slow compile never replaces a newer one. */
    private revision = 0;

    private constructor(
        private readonly device: GPUDevice,
        private readonly context: GPUCanvasContext
    ) {
        context.configure({ device, format: this.format, alphaMode: 'opaque' });

        const visibility = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
        this.layout = device.createBindGroupLayout({
            entries: [
                ...UNIFORMS.map((_, binding) => ({ binding, visibility, buffer: {} })),
                ...CHANNELS.map((_, i) => ({ binding: FIRST_CHANNEL + i, visibility, texture: {} })),
                ...SAMPLERS.map((_, i) => ({ binding: FIRST_SAMPLER + i, visibility, sampler: {} }))
            ]
        });
        this.pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
        this.uniforms = device.createBuffer({ size: this.uniformData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

        this.samplers = (['clamp-to-edge', 'repeat'] as const).flatMap((wrap) => {
            const address = { addressModeU: wrap, addressModeV: wrap };
            return [
                device.createSampler(address),
                device.createSampler({ ...address, magFilter: 'linear', minFilter: 'linear' }),
                device.createSampler({ ...address, magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' })
            ];
        });
        // What an unconnected channel reads: transparent black
        this.empty = device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING }).createView();

        const module = device.createShaderModule({ code: PRESENT });
        this.presentPipeline = device.createRenderPipeline({ layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format: this.format }] } });
    }

    async setProject(project: Project): Promise<Diagnostic[]> {
        const revision = ++this.revision;
        const common = project.passes.find((pass) => pass.type === 'common');
        const passes = project.passes.filter(isDrawable);

        for (const [id, state] of this.states) {
            if (passes.some((pass) => pass.id === id)) continue;
            state.targets?.forEach((texture) => texture.destroy());
            this.states.delete(id);
        }

        this.order = passes.map((pass) => {
            let state = this.states.get(pass.id);
            if (!state) {
                state = { pass, attempted: '', diagnostics: [], pipeline: null, targets: null, views: null, front: 0 };
                this.states.set(pass.id, state);
                this.allocate(state);
            }
            state.pass = pass;
            return state;
        });

        await Promise.all(
            this.order.map(async (state) => {
                const source = composeWgsl(state.pass, common);
                if (source.code === state.attempted) return;
                const result = await this.compile(state.pass, source);
                if (revision !== this.revision) return;
                state.attempted = source.code;
                state.diagnostics = result.diagnostics;
                if (result.pipeline) state.pipeline = result.pipeline;
            })
        );
        return dedupe(this.order.flatMap((state) => state.diagnostics));
    }

    private async compile(pass: Pass, source: ComposedSource): Promise<{ pipeline: GPURenderPipeline | null; diagnostics: Diagnostic[] }> {
        const { device } = this;
        device.pushErrorScope('validation');
        const module = device.createShaderModule({ code: source.code });
        void device.popErrorScope(); // The details come from getCompilationInfo
        const info = await module.getCompilationInfo();
        const diagnostics = info.messages.filter(({ type }) => type === 'error').map(({ lineNum, linePos, message }) => locate(source, pass.id, lineNum, linePos, message));
        if (diagnostics.length) return { pipeline: null, diagnostics };

        const mesh = pass.type === 'mesh';
        try {
            const pipeline = await device.createRenderPipelineAsync({
                label: pass.name,
                layout: this.pipelineLayout,
                vertex: {
                    module,
                    buffers: mesh
                        ? [{
                            arrayStride: VERTEX_FLOATS * 4,
                            attributes: [
                                { shaderLocation: 0, offset: 0, format: 'float32x3' },
                                { shaderLocation: 1, offset: 12, format: 'float32x3' },
                                { shaderLocation: 2, offset: 24, format: 'float32x2' }
                            ]
                        }]
                        : []
                },
                fragment: { module, targets: [{ format: PASS_FORMAT }] },
                depthStencil: mesh ? { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' } : undefined
            });
            return { pipeline, diagnostics: [] };
        } catch (error) {
            return { pipeline: null, diagnostics: [{ passId: pass.id, line: 1, column: 1, message: error instanceof Error ? error.message : String(error) }] };
        }
    }

    private allocate(state: PassState) {
        state.targets?.forEach((texture) => texture.destroy());
        state.targets = state.views = null;
        if (!this.width || !this.height) return;
        const create = () =>
            this.device.createTexture({
                label: state.pass.name,
                size: [this.width, this.height],
                format: PASS_FORMAT,
                usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING
            });
        state.targets = [create(), create()];
        state.views = [state.targets[0].createView(), state.targets[1].createView()];
    }

    resize(width: number, height: number) {
        if (width === this.width && height === this.height) return;
        this.width = width;
        this.height = height;
        this.depth?.destroy();
        this.depth = this.device.createTexture({ size: [width, height], format: DEPTH_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT });
        this.order.forEach((state) => this.allocate(state));
    }

    reset() {
        // New textures start cleared
        this.order.forEach((state) => this.allocate(state));
    }

    private mesh(model: ModelName): MeshBuffers {
        let mesh = this.meshes.get(model);
        if (!mesh) {
            const { vertices, indices } = createGeometry(model);
            mesh = {
                vertices: this.device.createBuffer({ size: vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }),
                indices: this.device.createBuffer({ size: indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST }),
                count: indices.length
            };
            this.device.queue.writeBuffer(mesh.vertices, 0, vertices);
            this.device.queue.writeBuffer(mesh.indices, 0, indices);
            this.meshes.set(model, mesh);
        }
        return mesh;
    }

    private writeUniforms({ time, timeDelta, frame, refreshRate, date, mouse, scene }: FrameState) {
        const slot = (name: (typeof UNIFORMS)[number]['name']) => UNIFORMS.findIndex((uniform) => uniform.name === name) * UNIFORM_SLOT;
        const floats = (name: (typeof UNIFORMS)[number]['name'], values: ArrayLike<number>, offset = 0) => new Float32Array(this.uniformData, slot(name) + offset * 4, values.length).set(values);
        const int = (name: (typeof UNIFORMS)[number]['name'], value: number) => new Int32Array(this.uniformData, slot(name), 1).set([value]);
        floats('iTime', [time]);
        floats('iTimeDelta', [timeDelta]);
        int('iFrame', frame);
        int('iRefreshRate', refreshRate);
        floats('iResolution', [this.width, this.height]);
        floats('iDate', date);
        floats('iMouse', [...mouse.pos, ...mouse.start, mouse.start[0] - mouse.pos[0], mouse.start[1] - mouse.pos[1], mouse.press, mouse.click, mouse.scroll]);
        floats('iScene', scene.model);
        floats('iScene', scene.view, 16);
        floats('iScene', scene.projection, 32);
        floats('iScene', scene.viewProjection, 48);
        floats('iScene', scene.cameraPos, 64);
        this.device.queue.writeBuffer(this.uniforms, 0, this.uniformData);
    }

    render(frame: FrameState) {
        if (!this.depth) return;
        this.writeUniforms(frame);
        const encoder = this.device.createCommandEncoder();

        for (const state of this.order) {
            const { pass, pipeline, views } = state;
            if (!pipeline || !views) continue;
            const back = state.front === 0 ? 1 : 0;
            const encoded = encoder.beginRenderPass({
                label: pass.name,
                colorAttachments: [{ view: views[back], clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' }],
                depthStencilAttachment: pass.type === 'mesh' ? { view: this.depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' } : undefined
            });
            encoded.setPipeline(pipeline);
            encoded.setBindGroup(0, this.bind(pass));
            if (pass.type === 'mesh') {
                const mesh = this.mesh(pass.model ?? 'torus');
                encoded.setVertexBuffer(0, mesh.vertices);
                encoded.setIndexBuffer(mesh.indices, 'uint32');
                encoded.drawIndexed(mesh.count);
            } else {
                encoded.draw(3);
            }
            encoded.end();
            state.front = back;
        }
        this.device.queue.submit([encoder.finish()]);
    }

    private bind(pass: Pass): GPUBindGroup {
        return this.device.createBindGroup({
            layout: this.layout,
            entries: [
                ...UNIFORMS.map(({ size }, binding) => ({ binding, resource: { buffer: this.uniforms, offset: binding * UNIFORM_SLOT, size } })),
                ...CHANNELS.map((_, i) => ({ binding: FIRST_CHANNEL + i, resource: this.finished(pass.channels[i]?.passId) ?? this.empty })),
                ...this.samplers.map((resource, i) => ({ binding: FIRST_SAMPLER + i, resource }))
            ]
        });
    }

    private finished(passId: string | undefined): GPUTextureView | undefined {
        const state = passId ? this.states.get(passId) : undefined;
        return state?.views?.[state.front];
    }

    present(passId: string) {
        const encoder = this.device.createCommandEncoder();
        const pass = encoder.beginRenderPass({ colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] });
        pass.setPipeline(this.presentPipeline);
        pass.setBindGroup(
            0,
            this.device.createBindGroup({
                layout: this.presentPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: this.finished(passId) ?? this.empty },
                    { binding: 1, resource: this.samplers[1] }
                ]
            })
        );
        pass.draw(3);
        pass.end();
        this.device.queue.submit([encoder.finish()]);
    }

    dispose() {
        this.revision++;
        this.order = [];
        this.states.clear();
        this.context.unconfigure();
        this.device.destroy();
    }
}
