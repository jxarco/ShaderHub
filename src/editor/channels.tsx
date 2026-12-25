import { Select, SelectContent, SelectGroup, SelectItem, SelectLabel, SelectTrigger, SelectValue } from '@/components/ui/select';
import { fileUrl } from '@/data/community';
import type { Engine } from '@/engine/engine';
import { BUILTIN_IMAGES, builtinAsset, FILTERS, isDrawable, MICROPHONE, VOLUME_FILTERS, WEBCAM, WRAPS, type BuiltinImage, type Channel, type Pass, type Project, type TextureChannel } from '@/format/project';
import type { V1Asset } from '@/format/v1';
import { useAssets } from '@/hooks/use-assets';
import { useLocalImages } from '@/hooks/use-local-images';
import { MediaControls } from './media-controls';

const NONE = 'none';
const FILTER_NAMES = { linear: 'Linear', nearest: 'Nearest', mipmap: 'Mipmap' };
const WRAP_NAMES = { clamp: 'Clamp', repeat: 'Repeat' };

/** What the code calls a channel, when it has "#define foam iChannel0". */
const aliasOf = (code: string, i: number) => new RegExp(`^\\s*#define\\s+(\\w+)\\s+iChannel${i}\\s*$`, 'm').exec(code)?.[1];

/** The kind of a channel and what it reads: what the list needs to tell them apart. */
const toValue = (channel: Channel) => (!channel ? NONE : channel.kind === 'keyboard' ? 'keyboard ' : `${channel.kind} ${channel.kind === 'pass' ? channel.passId : channel.asset}`);

function toChannel(value: string, old: Channel): Channel {
    const [, kind, asset] = /^(\w+) (.*)$/.exec(value) ?? [];
    const { filter, wrap } = old?.kind === 'texture' || old?.kind === 'video' ? old : ({ filter: 'linear', wrap: 'repeat' } as const);
    switch (kind) {
        case 'pass':
            return { kind, passId: asset };
        case 'keyboard':
            return { kind };
        case 'sound':
        case 'cubemap':
            return { kind, asset };
        case 'video':
            return { kind, asset, filter, wrap };
        case 'texture':
            return { kind, asset, filter, wrap, ...(old?.kind === 'texture' && old.linear && { linear: true }) };
        default:
            return null;
    }
}

const ASSET_GROUPS = { texture: 'Textures', cubemap: 'Cubemaps', sound: 'Sounds', video: 'Videos' };
const assetOf = ({ fileId, url }: V1Asset) => fileId || url || '';

interface Props {
    project: Project;
    pass: Pass;
    engine: Engine | null;
    onChange: (channels: Channel[]) => void;
}

/** What the selected pass reads through iChannel0 to iChannel3. */
export function Channels({ project, pass, engine, onChange }: Props) {
    const assets = useAssets();
    const images = useLocalImages(pass.channels);
    const order = project.passes.indexOf(pass);
    const change = (i: number, channel: Channel) => onChange(pass.channels.map((old, j) => (j === i ? channel : old)));
    return (
        <section aria-label="Channels" className="flex flex-col gap-3 p-4">
            <h2 className="text-sm font-medium">
                Channels <span className="font-normal text-muted-foreground">of {pass.name}</span>
            </h2>
            <div className="grid grid-cols-2 gap-x-4 gap-y-3 xl:grid-cols-4">
                {pass.channels.map((channel, i) => (
                    <div key={i} className="flex min-w-0 flex-col gap-1.5">
                        <label htmlFor={`channel-${i}`} className="truncate font-mono text-xs text-muted-foreground">
                            iChannel{i} <span className="text-foreground">{aliasOf(pass.code, i)}</span>
                        </label>
                        <Select value={toValue(channel)} onValueChange={(value) => change(i, toChannel(value, channel))}>
                            <SelectTrigger id={`channel-${i}`} className="w-full">
                                <SelectValue placeholder="Texture" />
                            </SelectTrigger>
                            {/* Long lists need the side with more room */}
                            <SelectContent position="popper" className="max-h-80">
                                <SelectItem value={NONE}>Nothing</SelectItem>
                                <SelectGroup>
                                    <SelectLabel>Passes</SelectLabel>
                                    {project.passes.filter(isDrawable).map((source) => (
                                        <SelectItem key={source.id} value={`pass ${source.id}`}>
                                            {source.name}
                                            {project.passes.indexOf(source) >= order && ' (previous frame)'}
                                        </SelectItem>
                                    ))}
                                </SelectGroup>
                                <SelectGroup>
                                    <SelectLabel>Yours</SelectLabel>
                                    <SelectItem value="keyboard ">Keyboard</SelectItem>
                                    <SelectItem value={`sound ${MICROPHONE}`}>Microphone</SelectItem>
                                    <SelectItem value={`video ${WEBCAM}`}>Webcam</SelectItem>
                                    {images.map(({ asset, name, url }) => (
                                        <SelectItem key={asset} value={`texture ${asset}`} textValue={name}>
                                            <img src={url} alt="" className="size-5 rounded-sm object-cover" /> <span className="truncate">{name}</span>
                                        </SelectItem>
                                    ))}
                                </SelectGroup>
                                <SelectGroup>
                                    <SelectLabel>Basic images</SelectLabel>
                                    {(Object.keys(BUILTIN_IMAGES) as BuiltinImage[]).map((name) => (
                                        <SelectItem key={name} value={`texture ${builtinAsset(name)}`}>
                                            {BUILTIN_IMAGES[name]}
                                        </SelectItem>
                                    ))}
                                </SelectGroup>
                                {assets &&
                                    Object.entries(ASSET_GROUPS).map(([category, title]) => (
                                        <SelectGroup key={category}>
                                            <SelectLabel>{title}</SelectLabel>
                                            {assets
                                                .filter((asset) => asset.category === category && assetOf(asset))
                                                .map((asset) => (
                                                    <SelectItem key={assetOf(asset)} value={`${category} ${assetOf(asset)}`} textValue={asset.name}>
                                                        {(asset.preview ?? category === 'texture') && <img src={fileUrl(asset.preview ?? asset.fileId)} alt="" loading="lazy" className="size-5 rounded-sm object-cover" />}{' '}
                                                        <span className="truncate">{asset.name}</span>
                                                    </SelectItem>
                                                ))}
                                        </SelectGroup>
                                    ))}
                            </SelectContent>
                        </Select>
                        {/* WGSL chooses a sampler in the code instead */}
                        {project.language === 'glsl' && (channel?.kind === 'texture' || channel?.kind === 'video') && (
                            <ReadOptions index={i} filters={FILTERS} filter={channel.filter} wrap={channel.wrap} onChange={(changes) => change(i, { ...channel, ...changes })} />
                        )}
                        {project.language === 'glsl' && channel?.kind === 'pass' && project.passes.some(({ id, type }) => type === 'volume' && id === channel.passId) && (
                            <ReadOptions index={i} filters={VOLUME_FILTERS} filter={channel.filter ?? 'linear'} wrap={channel.wrap ?? 'clamp'} onChange={(changes) => change(i, { ...channel, ...changes })} />
                        )}
                        <MediaControls engine={engine} channel={channel} />
                        {channel?.kind === 'keyboard' && <p className="text-xs text-muted-foreground">Click the picture, then use the keys.</p>}
                    </div>
                ))}
            </div>
        </section>
    );
}

interface ReadOptionsProps<Filter> {
    index: number;
    filters: readonly Filter[];
    filter: Filter;
    wrap: TextureChannel['wrap'];
    onChange: (changes: { filter?: Filter; wrap?: TextureChannel['wrap'] }) => void;
}

function ReadOptions<Filter extends TextureChannel['filter']>({ index, filters, filter, wrap, onChange }: ReadOptionsProps<Filter>) {
    return (
        <div className="flex flex-wrap gap-1.5">
            <Select value={filter} onValueChange={(filter) => onChange({ filter: filter as Filter })}>
                <SelectTrigger size="sm" className="flex-auto" aria-label={`Filter of iChannel${index}`}>
                    <SelectValue />
                </SelectTrigger>
                <SelectContent>
                    {filters.map((filter) => (
                        <SelectItem key={filter} value={filter}>
                            {FILTER_NAMES[filter]}
                        </SelectItem>
                    ))}
                </SelectContent>
            </Select>
            <Select value={wrap} onValueChange={(wrap) => onChange({ wrap: wrap as TextureChannel['wrap'] })}>
                <SelectTrigger size="sm" className="flex-auto" aria-label={`Wrap of iChannel${index}`}>
                    <SelectValue />
                </SelectTrigger>
                <SelectContent>
                    {WRAPS.map((wrap) => (
                        <SelectItem key={wrap} value={wrap}>
                            {WRAP_NAMES[wrap]}
                        </SelectItem>
                    ))}
                </SelectContent>
            </Select>
        </div>
    );
}
