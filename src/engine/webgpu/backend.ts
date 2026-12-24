import { isDrawable, MAX_UNIFORMS, type Channel, type ModelName, type Pass, type Project } from '@/format/project';
import { dedupe, locate } from '../compose';
import { createGeometry, VERTEX_FLOATS } from '../geometry';
import { CHECKER_CELL, EMPTY_VALUE, INSPECT_MODES, isEmptyValue, recorder, valueTypes, type InspectionRequest, type InspectMode, type ValueType } from '../inspect';
import { TextureLibrary, type TextureUrl } from '../textures';
import { UnsupportedError, type Backend, type Diagnostic, type FrameState, type InspectionResult } from '../types';
import { CHANNELS, composeInspection, composeWgsl, CUSTOM_UNIFORMS, DOWNSAMPLE, FIRST_CHANNEL, FIRST_SAMPLER, PRESENT, PRESENT_INSPECTION, SAMPLERS, UNIFORM_SLOT, UNIFORMS, type WgslSource } from './source';

const PASS_FORMAT: GPUTextureFormat = 'rgba16float';
const IMAGE_FORMAT: GPUTextureFormat = 'rgba8unorm';
/** Turns colors into light as it reads them. */
const LINEAR_IMAGE_FORMAT: GPUTextureFormat = 'rgba8unorm-srgb';
const DEPTH_FORMAT: GPUTextureFormat = 'depth24plus';
/** Full precision, so what you read is what the shader computed. */
const INSPECTION_FORMAT: GPUTextureFormat = 'rgba32float';

interface PassState {
    pass: Pass;
    /** Source of the last compile attempt, to skip passes that did not change. */
    attempted: string;
    diagnostics: Diagnostic[];
    pipeline: GPURenderPipeline | null;
    /** Names of the uniforms of that pipeline, in order. */
    uniformNames: string[];
    uniforms: GPUBuffer;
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

interface Inspection {
    passId: string;
    pipeline: GPURenderPipeline;
    type: ValueType;
}

const VALUE_TYPES = valueTypes('wgsl');

export class WebGPUBackend implements Backend {
    static async create(canvas: HTMLCanvasElement, onLost: (reason: string) => void, textureUrl: TextureUrl): Promise<WebGPUBackend> {
        const adapter = (await navigator.gpu?.requestAdapter()) ?? (await navigator.gpu?.requestAdapter({ featureLevel: 'compatibility' }));
        const context = adapter && canvas.getContext('webgpu');
        if (!adapter || !context) throw new UnsupportedError('This browser cannot run WebGPU.');
        const device = await adapter.requestDevice();
        void device.lost.then(({ reason, message }) => {
            if (reason !== 'destroyed') onLost(message);
        });
        return new WebGPUBackend(device, context, textureUrl);
    }

    private readonly format = navigator.gpu.getPreferredCanvasFormat();
    private readonly layout: GPUBindGroupLayout;
    private readonly pipelineLayout: GPUPipelineLayout;
    private readonly presentPipeline: GPURenderPipeline;
    private readonly uniforms: GPUBuffer;
    private readonly uniformData = new ArrayBuffer(UNIFORM_SLOT * (UNIFORMS.length + 1));
    private readonly samplers: GPUSampler[];
    private readonly empty: GPUTextureView;
    private readonly textures: TextureLibrary<GPUTextureView>;
    private readonly downsamplePipeline: GPURenderPipeline;
    private readonly linearDownsamplePipeline: GPURenderPipeline;
    private readonly meshes = new Map<ModelName, MeshBuffers>();
    private readonly states = new Map<string, PassState>();
    private order: PassState[] = [];
    private depth: GPUTexture | null = null;
    private inspection: Inspection | null = null;
    private inspectionTarget: GPUTexture | null = null;
    private inspectionRevision = 0;
    private readonly inspectionPipeline: GPURenderPipeline;
    private readonly inspectionOptions: GPUBuffer;
    private width = 0;
    private height = 0;
    /** Rises with every setProject, so a slow compile never replaces a newer one. */
    private revision = 0;

    private constructor(
        private readonly device: GPUDevice,
        private readonly context: GPUCanvasContext,
        textureUrl: TextureUrl
    ) {
        context.configure({ device, format: this.format, alphaMode: 'opaque' });

        const visibility = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
        this.layout = device.createBindGroupLayout({
            entries: [
                ...UNIFORMS.map((_, binding) => ({ binding, visibility, buffer: {} })),
                ...CHANNELS.map((_, i) => ({ binding: FIRST_CHANNEL + i, visibility, texture: {} })),
                ...SAMPLERS.map((_, i) => ({ binding: FIRST_SAMPLER + i, visibility, sampler: {} })),
                { binding: CUSTOM_UNIFORMS, visibility, buffer: {} }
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

        const downsample = device.createShaderModule({ code: DOWNSAMPLE });
        const downsampleTo = (format: GPUTextureFormat) => device.createRenderPipeline({ layout: 'auto', vertex: { module: downsample }, fragment: { module: downsample, targets: [{ format }] } });
        this.downsamplePipeline = downsampleTo(IMAGE_FORMAT);
        this.linearDownsamplePipeline = downsampleTo(LINEAR_IMAGE_FORMAT);
        this.textures = new TextureLibrary(textureUrl, (bitmap, linear) => this.uploadImage(bitmap, linear));

        const inspectionModule = device.createShaderModule({ code: PRESENT_INSPECTION });
        this.inspectionPipeline = device.createRenderPipeline({
            layout: 'auto',
            vertex: { module: inspectionModule },
            fragment: { module: inspectionModule, targets: [{ format: this.format }] }
        });
        this.inspectionOptions = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }

    async setProject(project: Project, onCompiled: () => void): Promise<Diagnostic[]> {
        const revision = ++this.revision;
        const common = project.passes.find((pass) => pass.type === 'common');
        const passes = project.passes.filter(isDrawable);

        for (const [id, state] of this.states) {
            if (passes.some((pass) => pass.id === id)) continue;
            state.targets?.forEach((texture) => texture.destroy());
            state.uniforms.destroy();
            this.states.delete(id);
        }

        this.order = passes.map((pass) => {
            let state = this.states.get(pass.id);
            if (!state) {
                const uniforms = this.device.createBuffer({ size: MAX_UNIFORMS * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
                state = { pass, attempted: '', diagnostics: [], pipeline: null, uniformNames: [], uniforms, targets: null, views: null, front: 0 };
                this.states.set(pass.id, state);
                this.allocate(state);
            }
            state.pass = pass;
            return state;
        });

        const loading = this.textures.load(passes);
        await Promise.all(
            this.order.map(async (state) => {
                const source = composeWgsl(state.pass, common);
                if (source.code === state.attempted) return;
                const uniformNames = (state.pass.uniforms ?? []).map(({ name }) => name);
                const result = await this.compile(state.pass, source);
                if (revision !== this.revision) return;
                state.attempted = source.code;
                state.diagnostics = result.diagnostics;
                if (result.pipeline) Object.assign(state, { pipeline: result.pipeline, uniformNames });
            })
        );
        onCompiled();
        const missing = await loading;
        return dedupe([...this.order.flatMap((state) => state.diagnostics), ...missing]);
    }

    setValues(project: Project) {
        for (const { id, uniforms } of project.passes) {
            const state = this.states.get(id);
            if (state) state.pass = { ...state.pass, uniforms };
        }
    }

    private uploadImage(bitmap: ImageBitmap, linear: boolean): GPUTextureView {
        const { device } = this;
        const format = linear ? LINEAR_IMAGE_FORMAT : IMAGE_FORMAT;
        const { width, height } = bitmap;
        const texture = device.createTexture({
            size: [width, height],
            format,
            mipLevelCount: Math.floor(Math.log2(Math.max(width, height))) + 1,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT
        });
        device.queue.copyExternalImageToTexture({ source: bitmap }, { texture }, [width, height]);

        const pipeline = linear ? this.linearDownsamplePipeline : this.downsamplePipeline;
        const encoder = device.createCommandEncoder();
        const level = (baseMipLevel: number) => texture.createView({ baseMipLevel, mipLevelCount: 1 });
        for (let i = 1; i < texture.mipLevelCount; i++) {
            const pass = encoder.beginRenderPass({ colorAttachments: [{ view: level(i), loadOp: 'clear', storeOp: 'store' }] });
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, device.createBindGroup({
                layout: pipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: level(i - 1) },
                    { binding: 1, resource: this.samplers[1] }
                ]
            }));
            pass.draw(3);
            pass.end();
        }
        device.queue.submit([encoder.finish()]);
        return texture.createView();
    }

    private async compile(pass: Pass, source: WgslSource): Promise<{ pipeline: GPURenderPipeline | null; diagnostics: Diagnostic[] }> {
        if (source.diagnostics.length) return { pipeline: null, diagnostics: source.diagnostics };
        const { module, errors } = await this.createModule(source.code);
        const diagnostics = errors.map(({ lineNum, linePos, message }) => locate(source, pass.id, lineNum, linePos, message));
        if (diagnostics.length) return { pipeline: null, diagnostics };
        try {
            return { pipeline: await this.createPipeline(pass, module, PASS_FORMAT), diagnostics: [] };
        } catch (error) {
            return { pipeline: null, diagnostics: [{ passId: pass.id, line: 1, column: 1, message: error instanceof Error ? error.message : String(error) }] };
        }
    }

    private async createModule(code: string) {
        this.device.pushErrorScope('validation');
        const module = this.device.createShaderModule({ code });
        void this.device.popErrorScope(); // The details come from getCompilationInfo
        const info = await module.getCompilationInfo();
        return { module, errors: info.messages.filter(({ type }) => type === 'error') };
    }

    private createPipeline(pass: Pass, module: GPUShaderModule, format: GPUTextureFormat): Promise<GPURenderPipeline> {
        const mesh = pass.type === 'mesh';
        return this.device.createRenderPipelineAsync({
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
                            { shaderLocation: 2, offset: 24, format: 'float32x2' },
                            { shaderLocation: 3, offset: 32, format: 'float32x4' }
                        ]
                    }]
                    : []
            },
            fragment: { module, targets: [{ format }] },
            depthStencil: mesh ? { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' } : undefined
        });
    }

    async inspect(request: InspectionRequest | null): Promise<InspectionResult> {
        const revision = ++this.inspectionRevision;
        const stale = () => revision !== this.inspectionRevision;
        if (!request) {
            this.inspection = null;
            this.inspectionTarget?.destroy();
            this.inspectionTarget = null;
            return 'unsupported';
        }
        // The last type is the best guess: it rarely changes while you type
        const last = this.inspection?.type;
        const types = last ? [last, ...VALUE_TYPES.filter((type) => type !== last)] : VALUE_TYPES;
        for (const variant of request.variants) {
            for (const type of types) {
                const code = variant(recorder(type));
                const { module, errors } = await this.createModule(composeInspection(code, request.stage));
                if (stale()) return 'unsupported';
                if (errors.length) continue;
                const pipeline = await this.createPipeline(code.pass, module, INSPECTION_FORMAT);
                if (stale()) return 'unsupported';
                this.inspection = { passId: request.passId, pipeline, type };
                this.inspectionTarget ??= this.createInspectionTarget();
                return type;
            }
        }
        const { pass, common } = request.original;
        const source = composeWgsl(pass, common);
        const { errors } = await this.createModule(source.code);
        if (stale()) return 'unsupported';
        if (errors.length || source.diagnostics.length) return 'broken';
        this.inspection = null;
        return 'unsupported';
    }

    private createInspectionTarget() {
        if (!this.width || !this.height) return null;
        return this.device.createTexture({
            label: 'Inspection',
            size: [this.width, this.height],
            format: INSPECTION_FORMAT,
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC
        });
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
        this.inspectionTarget?.destroy();
        this.inspectionTarget = this.inspection && this.createInspectionTarget();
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

        for (const { pass, uniformNames, uniforms } of this.order) {
            if (!uniformNames.length) continue;
            const values = new Float32Array(MAX_UNIFORMS * 4);
            uniformNames.forEach((name, i) => values.set(pass.uniforms?.find((uniform) => uniform.name === name)?.value ?? [], i * 4));
            this.device.queue.writeBuffer(uniforms, 0, values);
        }
    }

    render(frame: FrameState, onlyInspection: boolean) {
        if (!this.depth) return;
        this.writeUniforms(frame);
        const encoder = this.device.createCommandEncoder();

        for (const state of this.order) {
            const { pass, pipeline, views } = state;
            const { inspection, inspectionTarget } = this;
            const inspected = inspection?.passId === pass.id && inspectionTarget;
            // Before the pass finishes, so both read the same channels
            if (inspected) this.draw(encoder, pass, inspection.pipeline, inspectionTarget.createView(), EMPTY_VALUE);
            if (onlyInspection || !pipeline || !views) continue;
            const back = state.front === 0 ? 1 : 0;
            this.draw(encoder, pass, pipeline, views[back], 0);
            state.front = back;
        }
        this.device.queue.submit([encoder.finish()]);
    }

    private draw(encoder: GPUCommandEncoder, pass: Pass, pipeline: GPURenderPipeline, view: GPUTextureView, clear: number) {
        const mesh = pass.type === 'mesh' ? this.mesh(pass.model ?? 'torus') : null;
        const encoded = encoder.beginRenderPass({
            label: pass.name,
            colorAttachments: [{ view, clearValue: [clear, clear, clear, clear], loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: mesh ? { view: this.depth!.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' } : undefined
        });
        encoded.setPipeline(pipeline);
        encoded.setBindGroup(0, this.bind(pass));
        if (mesh) {
            encoded.setVertexBuffer(0, mesh.vertices);
            encoded.setIndexBuffer(mesh.indices, 'uint32');
            encoded.drawIndexed(mesh.count);
        } else {
            encoded.draw(3);
        }
        encoded.end();
    }

    private bind(pass: Pass): GPUBindGroup {
        return this.device.createBindGroup({
            layout: this.layout,
            entries: [
                ...UNIFORMS.map(({ size }, binding) => ({ binding, resource: { buffer: this.uniforms, offset: binding * UNIFORM_SLOT, size } })),
                ...CHANNELS.map((_, i) => ({ binding: FIRST_CHANNEL + i, resource: this.source(pass.channels[i] ?? null) ?? this.empty })),
                ...this.samplers.map((resource, i) => ({ binding: FIRST_SAMPLER + i, resource })),
                { binding: CUSTOM_UNIFORMS, resource: { buffer: this.states.get(pass.id)!.uniforms } }
            ]
        });
    }

    /** What a channel reads right now. */
    private source(channel: Channel): GPUTextureView | undefined {
        if (!channel) return undefined;
        return channel.kind === 'texture' ? this.textures.get(channel) : this.finished(channel.passId);
    }

    private finished(passId: string): GPUTextureView | undefined {
        const state = this.states.get(passId);
        return state?.views?.[state.front];
    }

    present(passId: string) {
        this.presentWith(this.presentPipeline, [
            { binding: 0, resource: this.finished(passId) ?? this.empty },
            { binding: 1, resource: this.samplers[1] }
        ]);
    }

    presentInspection(mode: InspectMode) {
        if (!this.inspection || !this.inspectionTarget) return;
        const options = new ArrayBuffer(16);
        new Uint32Array(options).set([INSPECT_MODES.indexOf(mode), this.inspection.type.components]);
        new Float32Array(options)[2] = CHECKER_CELL * devicePixelRatio;
        this.device.queue.writeBuffer(this.inspectionOptions, 0, options);
        this.presentWith(this.inspectionPipeline, [
            { binding: 0, resource: this.inspectionTarget.createView() },
            { binding: 1, resource: { buffer: this.inspectionOptions } }
        ]);
    }

    private presentWith(pipeline: GPURenderPipeline, entries: GPUBindGroupEntry[]) {
        const encoder = this.device.createCommandEncoder();
        const pass = encoder.beginRenderPass({ colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
        pass.draw(3);
        pass.end();
        this.device.queue.submit([encoder.finish()]);
    }

    async readInspection(x: number, y: number): Promise<number[] | null> {
        if (!this.inspectionTarget) return null;
        const buffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const encoder = this.device.createCommandEncoder();
        encoder.copyTextureToBuffer({ texture: this.inspectionTarget, origin: [x, y] }, { buffer }, [1, 1]);
        this.device.queue.submit([encoder.finish()]);
        await buffer.mapAsync(GPUMapMode.READ);
        const values = Array.from(new Float32Array(buffer.getMappedRange()));
        buffer.destroy();
        return isEmptyValue(values) ? null : values;
    }

    dispose() {
        this.revision++;
        this.inspectionRevision++;
        this.order = [];
        this.states.clear();
        this.textures.close();
        this.context.unconfigure();
        this.device.destroy();
    }
}
