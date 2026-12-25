import { DEFAULT_VOLUME_SIZE, isDrawable, MAX_CHANNELS, MAX_UNIFORMS, type Channel, type ModelName, type Pass, type Project } from '@/format/project';
import { closestSamples, WEBGPU_SAMPLES } from '../antialiasing';
import { dedupe, locate } from '../compose';
import { createGeometry, VERTEX_FLOATS } from '../geometry';
import { CHECKER_CELL, EMPTY_VALUE, INSPECT_MODES, isEmptyValue, recorder, valueTypes, type InspectionRequest, type InspectMode, type ValueType } from '../inspect';
import { inputKey, type InputFrame } from '../inputs';
import { TextureLibrary, type TextureUrl } from '../textures';
import { UnsupportedError, type Backend, type Diagnostic, type FrameState, type InspectionResult } from '../types';
import { isStill, placeSlice, readsChannels } from '../volume';
import type { EntryPoint, Storage } from './compute';
import { composeInspection, composeWgsl, CUSTOM_UNIFORMS, DOWNSAMPLE, FINISH_MESH, FIRST_CHANNEL, FIRST_SAMPLER, PRESENT, PRESENT_INSPECTION, PRESENT_VOLUME, SAMPLERS, SCREEN, UNIFORM_SLOT, UNIFORMS, type Shape, type Size, type WgslModule, type WgslSource } from './source';

const PASS_FORMAT: GPUTextureFormat = 'rgba16float';
const IMAGE_FORMAT: GPUTextureFormat = 'rgba8unorm';
/** Turns colors into light as it reads them. */
const LINEAR_IMAGE_FORMAT: GPUTextureFormat = 'rgba8unorm-srgb';
const DEPTH_FORMAT: GPUTextureFormat = 'depth24plus';
const COVERAGE_FORMAT: GPUTextureFormat = 'r8unorm';
/** Full precision, so what you read is what the shader computed. */
const INSPECTION_FORMAT: GPUTextureFormat = 'rgba32float';

/** Runs the code of a pass, with what it needs to know to give it its resources. */
interface Program {
    /** By channel. The pass can already have others, while its new code does not compile. */
    shapes: Shape[];
    layout: GPUBindGroupLayout;
    storages: Storage[];
    storageLayout: GPUBindGroupLayout | null;
    render: GPURenderPipeline | null;
    /** How many times it draws each pixel of a mesh. The one that is running can still have the ones from before. */
    samples: number;
    compute: { entry: EntryPoint; pipeline: GPUComputePipeline }[];
    /** A volume whose code gives the same every frame. */
    still: boolean;
    /** How many voxels it fills on each side, in a volume. */
    size: number;
}

interface PassState {
    pass: Pass;
    /** Source of the last compile attempt, to skip passes that did not change. */
    attempted: string;
    diagnostics: Diagnostic[];
    program: Program | null;
    /** Functions that only run once, and already did. */
    done: Set<string>;
    /** Names of the uniforms of that program, in order. */
    uniformNames: string[];
    uniforms: GPUBuffer;
    targets: [GPUTexture, GPUTexture] | null;
    views: [GPUTextureView, GPUTextureView] | null;
    /** How much of each pixel the model fills. Only meshes with smooth edges have it. */
    coverage: GPUTexture | null;
    /** Whether a still volume already has what its program gives. */
    filled: boolean;
    /** Index of the last finished texture. */
    front: 0 | 1;
}

/** Where meshes are drawn before their edges are smooth. The passes take turns to use it. */
interface SmoothTarget {
    color: GPUTexture;
    coverage: GPUTexture;
    depth: GPUTexture;
    /** The color, with one sample for each pixel. */
    mixed: GPUTexture;
}

interface MeshBuffers {
    vertices: GPUBuffer;
    indices: GPUBuffer;
    count: number;
}

interface Inspection {
    passId: string;
    program: Program;
    type: ValueType;
}

const VALUE_TYPES = valueTypes('wgsl');
/** What the compiler says does not tell you what to do. */
const NOT_IN_COMPUTE = 'This compares a pixel with the ones around it, and there are no pixels here. To read a texture, use textureSampleLevel';

export class WebGPUBackend implements Backend {
    static async create(canvas: HTMLCanvasElement, onLost: (reason: string) => void, textureUrl: TextureUrl, samples: number): Promise<WebGPUBackend> {
        const core = await navigator.gpu?.requestAdapter();
        const adapter = core ?? (await navigator.gpu?.requestAdapter({ featureLevel: 'compatibility' }));
        const context = adapter && canvas.getContext('webgpu');
        if (!adapter || !context) throw new UnsupportedError('This browser cannot run WebGPU.');
        // Storage can be as big as the canvas, which is more than what every device has to offer
        const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits;
        const device = await adapter.requestDevice({ requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } });
        void device.lost.then(({ reason, message }) => {
            if (reason !== 'destroyed') onLost(message);
        });
        return new WebGPUBackend(device, context, textureUrl, Boolean(core), samples);
    }

    private readonly format = navigator.gpu.getPreferredCanvasFormat();
    private readonly layouts = new Map<string, GPUBindGroupLayout>();
    private readonly presentPipeline: GPURenderPipeline;
    private readonly volumePipeline: GPURenderPipeline;
    private readonly uniforms: GPUBuffer;
    private readonly uniformData = new ArrayBuffer(UNIFORM_SLOT * (UNIFORMS.length + 1));
    private readonly samplers: GPUSampler[];
    private readonly empty: GPUTextureView;
    private readonly emptyCube: GPUTextureView;
    private readonly emptyVolume: GPUTextureView;
    private readonly inputs = new Map<string, { texture: GPUTexture; view: GPUTextureView }>();
    private readonly storages = new Map<string, GPUBuffer>();
    private readonly textures: TextureLibrary<GPUTextureView>;
    private readonly downsamplePipeline: GPURenderPipeline;
    private readonly linearDownsamplePipeline: GPURenderPipeline;
    private readonly meshes = new Map<ModelName, MeshBuffers>();
    private readonly states = new Map<string, PassState>();
    private order: PassState[] = [];
    private depth: GPUTexture | null = null;
    /** How many times each pixel of a mesh is drawn, for smooth edges. 0 when it is only once. */
    private samples: number;
    private smoothTarget: SmoothTarget | null = null;
    private readonly finishPipeline: GPURenderPipeline;
    /** The coverage of the passes that fill the canvas. */
    private readonly full: GPUTextureView;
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
        textureUrl: TextureUrl,
        /** Old devices cannot smooth the edges of half floats. */
        private readonly available: boolean,
        samples: number
    ) {
        this.samples = available ? closestSamples(samples, WEBGPU_SAMPLES) : 0;
        context.configure({ device, format: this.format, alphaMode: 'opaque' });

        this.uniforms = device.createBuffer({ size: this.uniformData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

        this.samplers = (['clamp-to-edge', 'repeat'] as const).flatMap((wrap) => {
            const address = { addressModeU: wrap, addressModeV: wrap, addressModeW: wrap };
            return [
                device.createSampler(address),
                device.createSampler({ ...address, magFilter: 'linear', minFilter: 'linear' }),
                device.createSampler({ ...address, magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' })
            ];
        });
        // What an unconnected channel reads: transparent black
        this.empty = device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING }).createView();
        this.emptyCube = device.createTexture({ size: [1, 1, 6], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING }).createView({ dimension: 'cube' });
        this.emptyVolume = device.createTexture({ size: [1, 1, 1], dimension: '3d', format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING }).createView();

        const presentWith = (code: string) => {
            const module = device.createShaderModule({ code });
            return device.createRenderPipeline({ layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format: this.format }] } });
        };
        this.presentPipeline = presentWith(PRESENT);
        this.volumePipeline = presentWith(PRESENT_VOLUME);

        const finish = device.createShaderModule({ code: FINISH_MESH });
        this.finishPipeline = device.createRenderPipeline({ layout: 'auto', vertex: { module: finish }, fragment: { module: finish, targets: [{ format: PASS_FORMAT }] } });
        const full = device.createTexture({ size: [1, 1], format: COVERAGE_FORMAT, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        device.queue.writeTexture({ texture: full }, new Uint8Array([255]), {}, [1, 1]);
        this.full = full.createView();

        const downsample = device.createShaderModule({ code: DOWNSAMPLE });
        const downsampleTo = (format: GPUTextureFormat) => device.createRenderPipeline({ layout: 'auto', vertex: { module: downsample }, fragment: { module: downsample, targets: [{ format }] } });
        this.downsamplePipeline = downsampleTo(IMAGE_FORMAT);
        this.linearDownsamplePipeline = downsampleTo(LINEAR_IMAGE_FORMAT);
        this.textures = new TextureLibrary(textureUrl, { image: (bitmap, linear) => this.uploadImages([bitmap], linear), cubemap: (faces) => this.uploadImages(faces, false) });

        this.inspectionPipeline = presentWith(PRESENT_INSPECTION);
        this.inspectionOptions = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }

    async setProject(project: Project, onCompiled: () => void): Promise<Diagnostic[]> {
        const revision = ++this.revision;
        const common = project.passes.find((pass) => pass.type === 'common');
        const passes = project.passes.filter(isDrawable);

        for (const [id, state] of this.states) {
            if (passes.some((pass) => pass.id === id)) continue;
            state.targets?.forEach((texture) => texture.destroy());
            state.coverage?.destroy();
            state.uniforms.destroy();
            this.states.delete(id);
        }

        this.order = passes.map((pass) => {
            let state = this.states.get(pass.id);
            if (!state) {
                const uniforms = this.device.createBuffer({ size: MAX_UNIFORMS * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
                state = { pass, attempted: '', diagnostics: [], program: null, done: new Set(), uniformNames: [], uniforms, targets: null, views: null, coverage: null, filled: false, front: 0 };
                this.states.set(pass.id, state);
                this.allocate(state);
            }
            state.pass = pass;
            state.filled = false;
            return state;
        });

        const loading = this.textures.load(passes);
        await Promise.all(
            this.order.map(async (state) => {
                const source = composeWgsl(state.pass, common, this.size);
                // The pipelines of the meshes also have their samples inside
                const attempt = state.pass.type === 'mesh' ? `${this.samples} ${source.code}` : source.code;
                if (attempt === state.attempted) return;
                const uniformNames = (state.pass.uniforms ?? []).map(({ name }) => name);
                const result = await this.compile(state.pass, source, common);
                if (revision !== this.revision) return;
                state.attempted = attempt;
                state.diagnostics = result.diagnostics;
                if (!result.program) return;
                Object.assign(state, { program: result.program, uniformNames, done: new Set(), filled: false });
                // A new size waits for code that works with it
                if (state.pass.type === 'volume' && state.targets?.[0].width !== result.program.size) this.allocate(state);
                if (result.program.compute.some(({ entry }) => entry.once)) this.clearStorages(result.program.storages);
            })
        );
        if (revision === this.revision) this.allocateStorages();
        onCompiled();
        const missing = await loading;
        return dedupe([...this.order.flatMap((state) => state.diagnostics), ...missing]);
    }

    setValues(project: Project) {
        for (const { id, uniforms } of project.passes) {
            const state = this.states.get(id);
            if (state) Object.assign(state, { pass: { ...state.pass, uniforms }, filled: false });
        }
    }

    private get size(): Size {
        return { width: this.width, height: this.height };
    }

    setInput(key: string, { width, height, source }: InputFrame) {
        const { device } = this;
        let input = this.inputs.get(key);
        if (!input || input.texture.width !== width || input.texture.height !== height) {
            input?.texture.destroy();
            const texture = device.createTexture({ size: [width, height], format: IMAGE_FORMAT, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
            input = { texture, view: texture.createView() };
            this.inputs.set(key, input);
        }
        if (source instanceof HTMLVideoElement) device.queue.copyExternalImageToTexture({ source, flipY: true }, { texture: input.texture }, [width, height]);
        else device.queue.writeTexture({ texture: input.texture }, source as Uint8Array<ArrayBuffer>, { bytesPerRow: width * 4 }, [width, height]);
    }

    /** One image, or the six faces of a cubemap. */
    private uploadImages(bitmaps: ImageBitmap[], linear: boolean): GPUTextureView {
        const { device } = this;
        const format = linear ? LINEAR_IMAGE_FORMAT : IMAGE_FORMAT;
        const [{ width, height }] = bitmaps;
        const texture = device.createTexture({
            size: [width, height, bitmaps.length],
            format,
            mipLevelCount: Math.floor(Math.log2(Math.max(width, height))) + 1,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT
        });
        bitmaps.forEach((source, layer) => device.queue.copyExternalImageToTexture({ source }, { texture, origin: [0, 0, layer] }, [width, height]));

        const pipeline = linear ? this.linearDownsamplePipeline : this.downsamplePipeline;
        const encoder = device.createCommandEncoder();
        const level = (baseMipLevel: number, baseArrayLayer: number) => texture.createView({ dimension: '2d', baseMipLevel, mipLevelCount: 1, baseArrayLayer, arrayLayerCount: 1 });
        for (let layer = 0; layer < bitmaps.length; layer++) {
            for (let i = 1; i < texture.mipLevelCount; i++) {
                const pass = encoder.beginRenderPass({ colorAttachments: [{ view: level(i, layer), loadOp: 'clear', storeOp: 'store' }] });
                pass.setPipeline(pipeline);
                pass.setBindGroup(0, device.createBindGroup({
                    layout: pipeline.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: level(i - 1, layer) },
                        { binding: 1, resource: this.samplers[1] }
                    ]
                }));
                pass.draw(3);
                pass.end();
            }
        }
        device.queue.submit([encoder.finish()]);
        return texture.createView({ dimension: bitmaps.length === 6 ? 'cube' : '2d' });
    }

    private async compile(pass: Pass, source: WgslSource, common: Pass | undefined): Promise<{ program: Program | null; diagnostics: Diagnostic[] }> {
        if (source.diagnostics.length) return { program: null, diagnostics: source.diagnostics };
        const { module, errors } = await this.createModule(source.code);
        const diagnostics = errors.map(({ lineNum, linePos, message }) => locate(source, pass.id, lineNum, linePos, /cannot be used by compute/.test(message) ? NOT_IN_COMPUTE : message));
        const limit = this.device.limits.maxStorageBufferBindingSize;
        for (const { name, size, passId, line } of source.storages) if (size > limit) diagnostics.push({ passId, line, column: 1, message: `${name} needs ${Math.ceil(size / 2 ** 20)} MB, and this device allows ${Math.floor(limit / 2 ** 20)}` });
        if (diagnostics.length) return { program: null, diagnostics };
        try {
            return { program: { ...(await this.createProgram(pass, source, module, PASS_FORMAT)), still: isStill(pass, common) }, diagnostics: [] };
        } catch (error) {
            return { program: null, diagnostics: [{ passId: pass.id, line: 1, column: 1, message: error instanceof Error ? error.message : String(error) }] };
        }
    }

    private async createModule(code: string) {
        this.device.pushErrorScope('validation');
        const module = this.device.createShaderModule({ code });
        void this.device.popErrorScope(); // The details come from getCompilationInfo
        const info = await module.getCompilationInfo();
        return { module, errors: info.messages.filter(({ type }) => type === 'error') };
    }

    private layout(key: string, create: () => GPUBindGroupLayoutEntry[]): GPUBindGroupLayout {
        let layout = this.layouts.get(key);
        if (!layout) {
            layout = this.device.createBindGroupLayout({ entries: create() });
            this.layouts.set(key, layout);
        }
        return layout;
    }

    private async createProgram(pass: Pass, { shapes, storages, entries }: WgslModule, module: GPUShaderModule, format: GPUTextureFormat): Promise<Program> {
        // Inspecting a volume draws a slice of it, which is not compute
        const compute = entries.length > 0;
        const writes = pass.type === 'compute';
        const viewDimension = writes ? ('2d' as const) : ('3d' as const);
        const visibility = compute ? GPUShaderStage.COMPUTE : GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
        const layout = this.layout(`${compute && viewDimension} ${shapes.join()}`, () => [
            ...UNIFORMS.map((_, binding) => ({ binding, visibility, buffer: {} })),
            ...shapes.map((viewDimension, i) => ({ binding: FIRST_CHANNEL + i, visibility, texture: { viewDimension } })),
            ...SAMPLERS.map((_, i) => ({ binding: FIRST_SAMPLER + i, visibility, sampler: {} })),
            { binding: CUSTOM_UNIFORMS, visibility, buffer: {} },
            ...(compute ? [{ binding: SCREEN, visibility, storageTexture: { access: 'write-only' as const, format: PASS_FORMAT, viewDimension } }] : [])
        ]);
        const storageLayout = storages.length
            ? this.layout(`storage ${compute} ${writes} ${storages.length}`, () => storages.map((_, binding) => ({ binding, visibility, buffer: { type: writes ? 'storage' : 'read-only-storage' } })))
            : null;
        const samples = pass.type === 'mesh' && format === PASS_FORMAT ? this.samples : 0;
        const program = { shapes, layout, storages, storageLayout, samples, still: false, size: pass.size ?? DEFAULT_VOLUME_SIZE };
        const pipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: storageLayout ? [layout, storageLayout] : [layout] });
        if (!compute) return { ...program, render: await this.createPipeline(pass, module, pipelineLayout, format, samples), compute: [] };
        const pipelines = entries.map(async (entry) => ({
            entry,
            pipeline: await this.device.createComputePipelineAsync({ label: `${pass.name} ${entry.name}`, layout: pipelineLayout, compute: { module, entryPoint: entry.name } })
        }));
        return { ...program, render: null, compute: await Promise.all(pipelines) };
    }

    /** Makes room for what the programs keep, and forgets what nobody uses. */
    private allocateStorages() {
        const sizes = new Map<string, number>();
        for (const { program } of this.order) for (const { name, size } of program?.storages ?? []) sizes.set(name, Math.max(size, sizes.get(name) ?? 0));
        for (const [name, buffer] of this.storages) {
            if (buffer.size === sizes.get(name)) continue;
            buffer.destroy();
            this.storages.delete(name);
        }
        for (const [label, size] of sizes) if (!this.storages.has(label)) this.storages.set(label, this.device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
    }

    /** What runs once expects to find its memory empty. */
    private clearStorages(storages: Storage[]) {
        const encoder = this.device.createCommandEncoder();
        for (const { name } of storages) {
            const buffer = this.storages.get(name);
            if (buffer) encoder.clearBuffer(buffer);
        }
        this.device.queue.submit([encoder.finish()]);
    }

    private createPipeline(pass: Pass, module: GPUShaderModule, layout: GPUPipelineLayout, format: GPUTextureFormat, samples: number): Promise<GPURenderPipeline> {
        const mesh = pass.type === 'mesh';
        return this.device.createRenderPipelineAsync({
            label: pass.name,
            layout,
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
            fragment: { module, targets: [{ format }, ...(samples ? [{ format: COVERAGE_FORMAT }] : [])] },
            multisample: samples ? { count: samples } : undefined,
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
                const source = composeInspection(code, request.stage, this.size);
                const { module, errors } = await this.createModule(source.code);
                if (stale()) return 'unsupported';
                if (errors.length) continue;
                const program = await this.createProgram(code.pass, source, module, INSPECTION_FORMAT);
                if (stale()) return 'unsupported';
                this.inspection = { passId: request.passId, program, type };
                this.inspectionTarget ??= this.createInspectionTarget();
                return type;
            }
        }
        const { pass, common } = request.original;
        const source = composeWgsl(pass, common, this.size);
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
        state.coverage?.destroy();
        state.targets = state.views = state.coverage = null;
        state.filled = false;
        const { name: label, type } = state.pass;
        const size = state.program?.size ?? state.pass.size ?? DEFAULT_VOLUME_SIZE;
        const volume = type === 'volume';
        if (!volume && (!this.width || !this.height)) return;
        const usage = GPUTextureUsage.TEXTURE_BINDING | (volume ? 0 : GPUTextureUsage.RENDER_ATTACHMENT) | (volume || type === 'compute' ? GPUTextureUsage.STORAGE_BINDING : 0);
        const create = () => this.device.createTexture({ label, size: volume ? [size, size, size] : [this.width, this.height], dimension: volume ? '3d' : '2d', format: PASS_FORMAT, usage });
        state.targets = [create(), create()];
        state.views = [state.targets[0].createView(), state.targets[1].createView()];
    }

    setSamples(samples: number) {
        this.samples = this.available ? closestSamples(samples, WEBGPU_SAMPLES) : 0;
    }

    /** Where a mesh leaves its coverage, if its program has smooth edges. */
    private coverageOf(state: PassState, { samples }: Program): GPUTexture | null {
        if (samples) return (state.coverage ??= this.device.createTexture({ size: [this.width, this.height], format: COVERAGE_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }));
        state.coverage?.destroy();
        return (state.coverage = null);
    }

    private createSmoothTarget(samples: number): SmoothTarget {
        const create = (format: GPUTextureFormat, sampleCount: number, usage = 0) =>
            this.device.createTexture({ label: 'Smooth edges', size: [this.width, this.height], format, sampleCount, usage: GPUTextureUsage.RENDER_ATTACHMENT | usage });
        return { color: create(PASS_FORMAT, samples), coverage: create(COVERAGE_FORMAT, samples), depth: create(DEPTH_FORMAT, samples), mixed: create(PASS_FORMAT, 1, GPUTextureUsage.TEXTURE_BINDING) };
    }

    private releaseSmoothTarget() {
        if (this.smoothTarget) for (const texture of Object.values(this.smoothTarget) as GPUTexture[]) texture.destroy();
        this.smoothTarget = null;
    }

    resize(width: number, height: number) {
        if (width === this.width && height === this.height) return;
        this.width = width;
        this.height = height;
        this.depth?.destroy();
        this.releaseSmoothTarget();
        this.depth = this.device.createTexture({ size: [width, height], format: DEPTH_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT });
        // A volume has its own size, and what it holds is still good
        for (const state of this.order) if (state.pass.type !== 'volume') this.allocate(state);
        this.inspectionTarget?.destroy();
        this.inspectionTarget = this.inspection && this.createInspectionTarget();
    }

    reset() {
        // New textures and buffers start cleared
        this.order.forEach((state) => {
            this.allocate(state);
            state.done.clear();
        });
        for (const buffer of this.storages.values()) buffer.destroy();
        this.storages.clear();
        this.allocateStorages();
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

    private writeUniforms({ time, timeDelta, frame, refreshRate, date, mouse, scene, slice }: FrameState) {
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
        floats('slice_', placeSlice(this.width, this.height, slice));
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
            const { pass, program, views } = state;
            const { inspection, inspectionTarget } = this;
            const inspected = inspection?.passId === pass.id && inspectionTarget;
            // Before the pass finishes, so both read the same channels
            if (inspected) this.draw(encoder, pass, inspection.program, inspectionTarget.createView(), EMPTY_VALUE);
            if (onlyInspection || !program || !views || (program.still && state.filled && !readsChannels(pass))) continue;
            state.filled = true;
            const back = state.front === 0 ? 1 : 0;
            if (program.render) this.draw(encoder, pass, program, views[back], 0, this.coverageOf(state, program));
            else this.compute(encoder, state, program, views[back]);
            state.front = back;
        }
        this.device.queue.submit([encoder.finish()]);
    }

    private compute(encoder: GPUCommandEncoder, { pass, done }: PassState, program: Program, view: GPUTextureView) {
        // Like in any other pass, what nobody writes is empty. A volume writes everything
        if (pass.type === 'compute') encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }] }).end();
        const encoded = encoder.beginComputePass({ label: pass.name });
        this.bind(encoded, pass, program, view);
        for (const { entry, pipeline } of program.compute) {
            if (entry.once && done.has(entry.name)) continue;
            done.add(entry.name);
            encoded.setPipeline(pipeline);
            const [x, y] = entry.groupSize;
            const [countX, countY, countZ] = entry.groups ?? [Math.ceil(this.width / x), Math.ceil(this.height / y), 1];
            encoded.dispatchWorkgroups(countX, countY, countZ);
        }
        encoded.end();
    }

    /** With somewhere to leave its coverage, the edges of a mesh are smooth. */
    private draw(encoder: GPUCommandEncoder, pass: Pass, program: Program, view: GPUTextureView, clear: number, coverage: GPUTexture | null = null) {
        const mesh = pass.type === 'mesh' ? this.mesh(pass.model ?? 'torus') : null;
        const smooth = coverage && (this.smoothTarget ??= this.createSmoothTarget(program.samples));
        const clearValue = [clear, clear, clear, clear];
        const encoded = encoder.beginRenderPass({
            label: pass.name,
            colorAttachments: smooth
                ? [
                    { view: smooth.color.createView(), resolveTarget: smooth.mixed.createView(), clearValue, loadOp: 'clear', storeOp: 'discard' },
                    { view: smooth.coverage.createView(), resolveTarget: coverage.createView(), clearValue, loadOp: 'clear', storeOp: 'discard' }
                ]
                : [{ view, clearValue, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: mesh ? { view: (smooth ? smooth.depth : this.depth!).createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' } : undefined
        });
        encoded.setPipeline(program.render!);
        this.bind(encoded, pass, program);
        if (mesh) {
            encoded.setVertexBuffer(0, mesh.vertices);
            encoded.setIndexBuffer(mesh.indices, 'uint32');
            encoded.drawIndexed(mesh.count);
        } else {
            encoded.draw(3);
        }
        encoded.end();
        if (!smooth) return;

        const finish = encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }] });
        finish.setPipeline(this.finishPipeline);
        finish.setBindGroup(0, this.device.createBindGroup({
            layout: this.finishPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: smooth.mixed.createView() },
                { binding: 1, resource: coverage.createView() }
            ]
        }));
        finish.draw(3);
        finish.end();
    }

    private bind(encoder: GPURenderPassEncoder | GPUComputePassEncoder, pass: Pass, { shapes, layout, storages, storageLayout }: Program, screen?: GPUTextureView) {
        const { device } = this;
        const uniforms = device.createBindGroup({
            layout,
            entries: [
                ...UNIFORMS.map(({ size }, binding) => ({ binding, resource: { buffer: this.uniforms, offset: binding * UNIFORM_SLOT, size } })),
                ...Array.from({ length: MAX_CHANNELS }, (_, i) => ({ binding: FIRST_CHANNEL + i, resource: this.source(pass.channels[i] ?? null, shapes[i]) })),
                ...this.samplers.map((resource, i) => ({ binding: FIRST_SAMPLER + i, resource })),
                { binding: CUSTOM_UNIFORMS, resource: { buffer: this.states.get(pass.id)!.uniforms } },
                ...(screen ? [{ binding: SCREEN, resource: screen }] : [])
            ]
        });
        encoder.setBindGroup(0, uniforms);
        if (storageLayout) encoder.setBindGroup(1, device.createBindGroup({ layout: storageLayout, entries: storages.map(({ name }, binding) => ({ binding, resource: { buffer: this.storages.get(name)! } })) }));
    }

    /** What a channel reads right now, if it is the kind of texture that the code expects. */
    private source(channel: Channel, shape: Shape): GPUTextureView {
        if (shape === '3d') return (channel?.kind === 'pass' && this.finished(channel.passId, true)) || this.emptyVolume;
        if (shape === 'cube') return (channel?.kind === 'cubemap' && this.textures.get(channel)) || this.emptyCube;
        if (!channel || channel.kind === 'cubemap') return this.empty;
        if (channel.kind === 'texture') return this.textures.get(channel) ?? this.empty;
        return (channel.kind === 'pass' ? this.finished(channel.passId) : this.inputs.get(inputKey(channel))?.view) ?? this.empty;
    }

    private finished(passId: string, volume = false): GPUTextureView | undefined {
        const state = this.states.get(passId);
        return (state?.pass.type === 'volume') === volume ? state?.views?.[state.front] : undefined;
    }

    present(passId: string) {
        const volume = this.finished(passId, true);
        if (volume) {
            const offset = UNIFORMS.findIndex(({ name }) => name === 'slice_') * UNIFORM_SLOT;
            return this.presentWith(this.volumePipeline, [
                { binding: 0, resource: volume },
                { binding: 1, resource: { buffer: this.uniforms, offset, size: 16 } }
            ]);
        }
        this.presentWith(this.presentPipeline, [
            { binding: 0, resource: this.finished(passId) ?? this.empty },
            { binding: 1, resource: this.samplers[1] },
            { binding: 2, resource: this.states.get(passId)?.coverage?.createView() ?? this.full }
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
