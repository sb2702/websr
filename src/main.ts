import WebGPUContext, {Precision, OutputFormat} from './context'
import WebSRRenderer from "./renderer";
import NeuralNetwork from "./networks/base_network";
import {NetworkList, NetworkName, NetworkArchitecture, networkArchitecture, NetworkScales, NetworkBufferCounts, NetworkBytesPerPixel,
        NetworkTilePadding, DisplayScale, NetworkMaxBufferBytesPerPixel, NetworkTileAlign} from "./networks/network_list";
import {Resolution, MediaSource, getSourceWidth, getSourceHeight, GPUTier, getGPUTier} from "./utils";
import {parseBinaryWeights, parseAnime4KWeights, parseX4VWeights, parseUNetWeights, isUNetWeights} from "./weights";
import UNetCNN from "./networks/unet/unet";
import {computeThumbnails, runGate} from "./layers/unet/calibrate";

export type {Precision, OutputFormat} from './context';
export type {Resolution, MediaSource, GPUTier} from './utils';
export type {NetworkName} from './networks/network_list';
export type {BinaryWeights, Anime4KWeights, UNetWeights} from './weights';


export interface WebSRParams {
    // Output canvas. Can be left out if every render() passes its own output texture.
    canvas?: HTMLCanvasElement | OffscreenCanvas,
    weights: any,
    network_name: NetworkName,
    gpu: GPUDevice,
    debug?: boolean;
    // Source resolution, to set everything up in the constructor instead of on the first
    // render(). Optional: render() detects it from the source either way.
    resolution?: Resolution,
    // Final canvas size. Defaults to the (resampled) source size × the network scale; any
    // other size is reached with a GPU bicubic resample of the network output.
    outputResolution?: Resolution,
    // Resample the source by 1/inputScale (on the GPU, antialiased bicubic) before the
    // network, e.g. 2 runs a 1080p source through the network at 960x540. The output
    // defaults to the resampled size × the network scale; pass outputResolution to keep
    // the nominal output size.
    inputScale?: number,
    // GPU capability tier, used to size the tile memory budget for large sources.
    // Defaults to tier 1 (~100 MB of network buffers per tile).
    tier?: GPUTier,
    // Compute precision for networks with an f16 path. 'auto' (default) uses f16 when the
    // device has shader-f16 (requested by WebSR.initWebGPU) and the runtime has Float16Array.
    precision?: Precision,
    // Format of the canvas / output texture. Defaults to the preferred 8-bit canvas format.
    // 'rgba16float' keeps 16 bits per channel from source to output, without clipping values
    // outside 0-1.
    outputFormat?: OutputFormat
}

export interface RenderOptions {
    // Write the result to this texture instead of the canvas. It must have the output
    // resolution, the outputFormat, and RENDER_ATTACHMENT | COPY_DST usage (add
    // TEXTURE_BINDING to sample it). Use a texture you created, not a canvas's current
    // texture, which can expire while render() is running.
    output?: GPUTexture,
    onTileProgress?: (done: number, total: number) => void
}


declare global {
    var context: WebGPUContext;
}


export default class WebSR {
    canvas: HTMLCanvasElement | OffscreenCanvas;
    context?: WebGPUContext;
    network?: NeuralNetwork;
    renderer?: WebSRRenderer;
    // Resolution each network pass runs at (one padded tile when tiling).
    processResolution?: Resolution;
    // Network input resolution: the source resolution divided by inputScale.
    canvasResolution?: Resolution;
    nominalTileResolution?: Resolution;
    debug?: boolean;
    scale: DisplayScale;
    tier: number;
    private params: WebSRParams;
    private initialized: boolean = false;
    // Per-video routing state for the conditional UNets (see calibrate()). Thumbnails are
    // network-independent; alpha is per weights object.
    private thumbs?: Float32Array;
    private alphaCache = new WeakMap<object, Float32Array>();
    private pendingCalibration?: Promise<void>;


    constructor(params: WebSRParams) {

        const arch = networkArchitecture(params.network_name);

        this.params = params;
        this.canvas = params.canvas ?? new OffscreenCanvas(1, 1);
        this.scale = NetworkScales[arch];
        this.debug = params.debug;

        this.tier = getGPUTier(params.tier);

        // If resolution is provided, initialize immediately
        if(params.resolution) {
            this.setup(this.networkInputResolution(params.resolution.width, params.resolution.height));
        }
    }

    // Network input resolution (before tiling). Same as the source resolution unless inputScale is set.
    get resolution(): Resolution | undefined {
        return this.canvasResolution;
    }

    private networkInputResolution(width: number, height: number): Resolution {
        const inputScale = this.params.inputScale && this.params.inputScale > 0 ? this.params.inputScale : 1;
        return {
            width: Math.max(1, Math.round(width / inputScale)),
            height: Math.max(1, Math.round(height / inputScale))
        };
    }

    // (Re)build everything for a network input resolution: tile plan, context, network, renderer.
    private setup(canvasResolution: Resolution) {
        if(this.context) {
            this.context.cleanup();
        }
        this.canvasResolution = canvasResolution;
        this.planTiles(canvasResolution.width, canvasResolution.height);
        this.initialize();
    }

    private initialize() {
        if(!this.processResolution || !this.canvasResolution) {
            throw new Error("Cannot initialize without resolution");
        }

        const outputResolution = this.params.outputResolution ?? {
            width: this.canvasResolution.width * this.scale,
            height: this.canvasResolution.height * this.scale,
        };

        this.canvas.width = outputResolution.width;
        this.canvas.height = outputResolution.height;

        this.context = new WebGPUContext(this.params.gpu, this.processResolution, this.canvasResolution, this.canvas as HTMLCanvasElement, this.scale, this.debug, outputResolution, this.params.precision, this.params.outputFormat);
        globalThis.context = this.context;

        const arch = networkArchitecture(this.params.network_name);
        this.network = new NetworkList[arch](this.params.weights);
        this.renderer = new WebSRRenderer(this.network, this.nominalTileResolution, NetworkTilePadding[arch]);

        // A conditional UNet starts on its training-average alpha; if calibrate() has run, apply
        // the video's alpha (cached: synchronously, before any frame; else gate now, render awaits).
        if (this.network instanceof UNetCNN && this.thumbs) {
            const weights = this.params.weights;
            const cached = this.alphaCache.get(weights);
            if (cached) {
                this.network.applyAlpha(cached);
            } else {
                this.pendingCalibration = this.network.calibrate(this.thumbs).then(a => { this.alphaCache.set(weights, a); });
            }
        }

        this.initialized = true;
    }


    // Switch network (and weights). Networks differ in scale and buffer count, so the tile
    // plan and context are rebuilt. Safe to call before the first render().
    switchNetwork(network: NetworkName, weights: any){
        const arch = networkArchitecture(network);

        this.params = { ...this.params, network_name: network, weights };
        this.scale = NetworkScales[arch];

        if(this.canvasResolution) {
            this.setup(this.canvasResolution);
        }
    }

    // Tile grid for a W x H source: nominal tile (stitched region) + processResolution (tile with
    // padding, what the network runs at). Networks with NetworkTileAlign get tiles on that grid;
    // networks with NetworkMaxBufferBytesPerPixel get padded tiles under the per-buffer binding limit.
    private planTiles(W: number, H: number) {
        const name = networkArchitecture(this.params.network_name);
        const pad = NetworkTilePadding[name];
        const align = NetworkTileAlign[name] ?? 1;
        const maxBuf = NetworkMaxBufferBytesPerPixel[name];
        const bindLimit = this.params.gpu.limits.maxStorageBufferBindingSize;
        let budget = WebSR.computeMaxTilePixels(name, this.tier, bindLimit);
        for (let attempt = 0; ; attempt++) {
            let nominal = WebSR.computeOptimalGrid(W, H, budget);
            const needsTiling = nominal.width < W || nominal.height < H;
            if (needsTiling && align > 1) {
                nominal = {width: Math.ceil(nominal.width / align) * align, height: Math.ceil(nominal.height / align) * align};
            }
            const process = needsTiling ? {width: nominal.width + 2 * pad, height: nominal.height + 2 * pad} : nominal;
            const fits = !maxBuf || process.width * process.height * maxBuf <= bindLimit;
            if (fits || attempt >= 12) {
                this.nominalTileResolution = nominal;
                this.processResolution = process;
                return;
            }
            budget = Math.floor(budget * 0.85);
        }
    }

    // Per-video routing for the conditional UNets (websr/gan-*): pass a few representative frames
    // (e.g. non-black preview frames). Each is pooled to a 32x32 thumbnail on the GPU; the active
    // UNet's gate turns them into the video's alpha, which is folded into its bottleneck weights,
    // so every later frame runs the plain dense network. Thumbnails are kept, so a later
    // switchNetwork() to another UNet re-gates them without needing the frames again (callers may
    // close VideoFrames once this resolves). For other networks it only stores the thumbnails and
    // returns null. Returns the active UNet's alpha, for logging. Optional: without it the UNets
    // use their training-average alpha.
    async calibrate(frames: (VideoFrame | ImageBitmap)[]): Promise<Float32Array | null> {
        this.thumbs = await computeThumbnails(this.params.gpu, frames);
        this.alphaCache = new WeakMap();
        this.pendingCalibration = undefined;
        const weights = this.params.weights;
        if (!isUNetWeights(weights)) return null;
        const alpha = this.network instanceof UNetCNN
            ? await this.network.calibrate(this.thumbs)
            : await runGate(this.params.gpu, weights, this.thumbs);     // applied in initialize()
        this.alphaCache.set(weights, alpha);
        return alpha;
    }

    // The stored 3x32x32 thumbnails (CHW per frame), for debugging / verification pages.
    get calibrationThumbnails(): Float32Array | undefined {
        return this.thumbs;
    }

    /** Change inputScale (see WebSRParams); the tile plan is redone on the next render(). */
    setInputScale(inputScale?: number){
        this.params = { ...this.params, inputScale };
        this.initialized = false;
    }

    /** Change the output (canvas) resolution; undefined restores the default (input × scale). */
    setOutputResolution(outputResolution?: Resolution){
        this.params = { ...this.params, outputResolution };

        if(this.canvasResolution) {
            this.setup(this.canvasResolution);
        }
    }


    // Binary weight parsers (see src/weights.ts). parseBinaryWeights handles every format
    // (A4K, X4V, UNT) by its magic; the others parse one format each.
    static parseBinaryWeights = parseBinaryWeights;
    static parseAnime4KWeights = parseAnime4KWeights;
    static parseX4VWeights = parseX4VWeights;
    static parseUNetWeights = parseUNetWeights;

    static async initWebGPU(): Promise<GPUDevice | false>{

        if(!navigator.gpu) return false;

        const adapter = await navigator.gpu.requestAdapter();

        if(!adapter) return false;

        // Request shader-f16 when available so networks with an f16 path (e.g. realesrgan/x4v3)
        // can use it. Harmless on devices that already have it; omitted otherwise.
        const requiredFeatures: GPUFeatureName[] = adapter.features.has('shader-f16') ? ['shader-f16'] : [];

        const device = await adapter.requestDevice({ requiredFeatures });

        if(!device) return false;

        return device;
    }

    // Compute max pixels a single tile can hold under two constraints:
    //   1) total memory budget (tier-dependent): sum of all buffers must fit
    //   2) per-buffer binding limit: no single buffer may exceed device.limits.maxStorageBufferBindingSize
    private static computeMaxTilePixels(networkName: NetworkArchitecture, tier = 1, deviceMaxStorageBufferBindingSize = 128 * 1024 * 1024): number {
        const bufferCount = NetworkBufferCounts[networkName];
        const bytesPerPixel = NetworkBytesPerPixel[networkName];

        let budgetBytes = 100e6;

        if(tier == 3){
            budgetBytes = 1000e6
        } else if (tier == 2){
            budgetBytes = 250e6
        } else if (tier == 1){
            budgetBytes = 100e6;
        } else{
            budgetBytes = 50e6;
        }

        let pixels = Math.floor(budgetBytes / (bufferCount * bytesPerPixel));
        const maxBuf = NetworkMaxBufferBytesPerPixel[networkName];
        if (maxBuf) pixels = Math.min(pixels, Math.floor(deviceMaxStorageBufferBindingSize / maxBuf));
        return pixels;
    }

    // Find tile dimensions that minimise the number of tiles (cols × rows) while keeping
    // each tile within maxTilePixels. Divides the source evenly so edge tiles are never
    // wasted — e.g. 1920×1080 with a 428k-pixel budget yields 5 tiles of 1920×216
    // rather than 12 tiles of 512×512 with a largely-empty bottom row.
    // Returns the full source dimensions unchanged when no tiling is needed.
    private static computeOptimalGrid(W: number, H: number, maxTilePixels: number): Resolution {
        if (W * H <= maxTilePixels) {
            return { width: W, height: H };
        }

        let bestCols = W, bestRows = H;

        for (let cols = 1; cols <= W; cols++) {
            const tileW = Math.ceil(W / cols);
            const maxTileH = Math.floor(maxTilePixels / tileW);
            if (maxTileH <= 0) break;
            const rows = Math.ceil(H / maxTileH);
            const tileH = Math.ceil(H / rows);

            if (tileW * tileH <= maxTilePixels && cols * rows < bestCols * bestRows) {
                bestCols = cols;
                bestRows = rows;
            }

            if (rows === 1) break;
        }

        return {
            width: Math.ceil(W / bestCols),
            height: Math.ceil(H / bestRows),
        };
    }


    // Upscale one frame/image to the canvas, or to options.output. Re-plans automatically when
    // the source resolution changes. onTileProgress (optional) fires as each tile completes on
    // the GPU; it can be passed directly or in the options.
    async render(source: MediaSource, options?: RenderOptions | RenderOptions['onTileProgress']){
        const {output, onTileProgress} = typeof options === 'function' ? {output: undefined, onTileProgress: options} : options ?? {};
        if(!output && !this.params.canvas) {
            throw new Error("render() needs an output texture when WebSR has no canvas");
        }
        if(!source) {
            throw new Error("render() requires a source parameter");
        }

        const canvasResolution = this.networkInputResolution(getSourceWidth(source), getSourceHeight(source));

        if(!this.initialized || !this.canvasResolution ||
           canvasResolution.width !== this.canvasResolution.width ||
           canvasResolution.height !== this.canvasResolution.height) {
            if(this.initialized) {
                console.log(`Resolution changed from ${this.canvasResolution?.width}x${this.canvasResolution?.height} to ${canvasResolution.width}x${canvasResolution.height}`);
            }
            this.setup(canvasResolution);
        }

        if (this.pendingCalibration) {
            await this.pendingCalibration;
            this.pendingCalibration = undefined;
        }

        await this.renderer!.render(source, onTileProgress, output);
    }

    async destroy(){
        if(this.context) {
            this.context.destroy();
        }
    }
}
