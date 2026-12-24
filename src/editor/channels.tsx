import { Select, SelectContent, SelectGroup, SelectItem, SelectLabel, SelectTrigger, SelectValue } from '@/components/ui/select';
import { fileUrl } from '@/data/community';
import { BUILTIN_IMAGES, builtinAsset, FILTERS, isDrawable, WRAPS, type BuiltinImage, type Channel, type Pass, type Project, type TextureChannel } from '@/format/project';
import { useLocalImages } from '@/hooks/use-local-images';
import { useTextures } from '@/hooks/use-textures';

const NONE = 'none';
const TEXTURE = 'texture:';
const FILTER_NAMES = { linear: 'Linear', nearest: 'Nearest', mipmap: 'Mipmap' };
const WRAP_NAMES = { clamp: 'Clamp', repeat: 'Repeat' };

/** What the code calls a channel, when it has "#define foam iChannel0". */
const aliasOf = (code: string, i: number) => new RegExp(`^\\s*#define\\s+(\\w+)\\s+iChannel${i}\\s*$`, 'm').exec(code)?.[1];

const toValue = (channel: Channel) => (!channel ? NONE : channel.kind === 'pass' ? channel.passId : TEXTURE + channel.asset);

function toChannel(value: string, old: Channel): Channel {
    if (value === NONE) return null;
    if (!value.startsWith(TEXTURE)) return { kind: 'pass', passId: value };
    const options = old?.kind === 'texture' ? old : ({ filter: 'linear', wrap: 'repeat' } as const);
    return { kind: 'texture', asset: value.slice(TEXTURE.length), filter: options.filter, wrap: options.wrap, ...(old?.kind === 'texture' && old.linear && { linear: true }) };
}

interface Props {
    project: Project;
    pass: Pass;
    onChange: (channels: Channel[]) => void;
}

/** What the selected pass reads through iChannel0 to iChannel3. */
export function Channels({ project, pass, onChange }: Props) {
    const textures = useTextures();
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
                                        <SelectItem key={source.id} value={source.id}>
                                            {source.name}
                                            {project.passes.indexOf(source) >= order && ' (previous frame)'}
                                        </SelectItem>
                                    ))}
                                </SelectGroup>
                                {images.length > 0 && (
                                    <SelectGroup>
                                        <SelectLabel>Your images</SelectLabel>
                                        {images.map(({ asset, name, url }) => (
                                            <SelectItem key={asset} value={TEXTURE + asset} textValue={name}>
                                                <img src={url} alt="" className="size-5 rounded-sm object-cover" /> <span className="truncate">{name}</span>
                                            </SelectItem>
                                        ))}
                                    </SelectGroup>
                                )}
                                <SelectGroup>
                                    <SelectLabel>Basic</SelectLabel>
                                    {(Object.keys(BUILTIN_IMAGES) as BuiltinImage[]).map((name) => (
                                        <SelectItem key={name} value={TEXTURE + builtinAsset(name)}>
                                            {BUILTIN_IMAGES[name]}
                                        </SelectItem>
                                    ))}
                                </SelectGroup>
                                {textures && (
                                    <SelectGroup>
                                        <SelectLabel>Textures</SelectLabel>
                                        {textures.map(({ fileId, name, preview }) => (
                                            <SelectItem key={fileId} value={TEXTURE + fileId} textValue={name}>
                                                <img src={fileUrl(preview ?? fileId)} alt="" loading="lazy" className="size-5 rounded-sm object-cover" /> <span className="truncate">{name}</span>
                                            </SelectItem>
                                        ))}
                                    </SelectGroup>
                                )}
                            </SelectContent>
                        </Select>
                        {/* WGSL chooses a sampler in the code instead */}
                        {channel?.kind === 'texture' && project.language === 'glsl' && <TextureOptions channel={channel} index={i} onChange={(next) => change(i, next)} />}
                    </div>
                ))}
            </div>
        </section>
    );
}

function TextureOptions({ channel, index, onChange }: { channel: TextureChannel; index: number; onChange: (channel: TextureChannel) => void }) {
    return (
        <div className="flex flex-wrap gap-1.5">
            <Select value={channel.filter} onValueChange={(filter) => onChange({ ...channel, filter: filter as TextureChannel['filter'] })}>
                <SelectTrigger size="sm" className="flex-auto" aria-label={`Filter of iChannel${index}`}>
                    <SelectValue />
                </SelectTrigger>
                <SelectContent>
                    {FILTERS.map((filter) => (
                        <SelectItem key={filter} value={filter}>
                            {FILTER_NAMES[filter]}
                        </SelectItem>
                    ))}
                </SelectContent>
            </Select>
            <Select value={channel.wrap} onValueChange={(wrap) => onChange({ ...channel, wrap: wrap as TextureChannel['wrap'] })}>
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
