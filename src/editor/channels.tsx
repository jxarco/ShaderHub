import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { isDrawable, type Channel, type Pass, type Project } from '@/format/project';

const NONE = 'none';

interface Props {
    project: Project;
    pass: Pass;
    onChange: (channels: Channel[]) => void;
}

/** What the selected pass reads through iChannel0 to iChannel3. */
export function Channels({ project, pass, onChange }: Props) {
    const order = project.passes.indexOf(pass);
    return (
        <section aria-label="Channels" className="flex flex-col gap-3 p-4">
            <h2 className="text-sm font-medium">
                Channels <span className="font-normal text-muted-foreground">of {pass.name}</span>
            </h2>
            <div className="grid grid-cols-2 gap-x-4 gap-y-3 xl:grid-cols-4">
                {pass.channels.map((channel, i) => (
                    <div key={i} className="flex min-w-0 flex-col gap-1.5">
                        <label htmlFor={`channel-${i}`} className="font-mono text-xs text-muted-foreground">
                            iChannel{i}
                        </label>
                        <Select
                            value={channel?.passId ?? NONE}
                            onValueChange={(value) => onChange(pass.channels.map((old, j) => (j !== i ? old : value === NONE ? null : { kind: 'pass', passId: value })))}
                        >
                            <SelectTrigger id={`channel-${i}`} className="w-full">
                                <SelectValue />
                            </SelectTrigger>
                            <SelectContent>
                                <SelectItem value={NONE}>Nothing</SelectItem>
                                {project.passes.filter(isDrawable).map((source) => (
                                    <SelectItem key={source.id} value={source.id}>
                                        {source.name}
                                        {project.passes.indexOf(source) >= order && ' (previous frame)'}
                                    </SelectItem>
                                ))}
                            </SelectContent>
                        </Select>
                    </div>
                ))}
            </div>
        </section>
    );
}
