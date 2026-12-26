import { Download } from 'lucide-react';
import { useState } from 'react';
import { Choice } from '@/components/choice';
import { IconButton } from '@/components/icon-button';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import type { Engine } from '@/engine/engine';
import type { Project } from '@/format/project';
import { FORMATS, hasOwnPace, LONGEST, RATES, SHAPE_NAMES, SHAPES, sizeLike, sizeOf, SIZES, type Format, type MovieFormat, type Shape } from './formats';
import type { Order } from './use-export';

interface Props {
    project: Project;
    engine: Engine | null;
    /** While the code has errors, only what the canvas shows can be exported. */
    broken: boolean;
    onExport: (order: Order) => void;
}

export function ExportDialog(props: Props) {
    const [open, setOpen] = useState(false);
    return (
        <>
            <IconButton label="Export" disabled={!props.engine} onClick={() => setOpen(true)}>
                <Download />
            </IconButton>
            <Dialog open={open} onOpenChange={setOpen}>
                <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-md">
                    <DialogHeader>
                        <DialogTitle>Export</DialogTitle>
                        <DialogDescription>A picture or a video of this shader, made in your browser.</DialogDescription>
                    </DialogHeader>
                    <Options {...props} engine={props.engine!} onExport={(order) => (setOpen(false), props.onExport(order))} />
                </DialogContent>
            </Dialog>
        </>
    );
}

type Movies<T> = Record<MovieFormat, T>;

/** What was chosen the last time, until the page closes. */
const chosen = {
    format: 'png' as Format,
    live: false,
    shape: 'wide' as Shape,
    /** For a PNG, 0 is the canvas as it is. */
    side: { png: 0, gif: 480, mp4: 1080, webm: 1080 } as Record<Format, number>,
    rate: { gif: 25, mp4: 60, webm: 60 } as Movies<number>,
    duration: { gif: 3, mp4: 5, webm: 5 } as Movies<number>,
    from: 0
};

const sideName = (format: Format, side: number) => (format === 'gif' ? `${side} px` : side === 2160 ? '4K' : `${side}p`);

/** A number from a text field, or null while it is not one that works. */
function numberIn(text: string, lowest: number, highest: number): number | null {
    const value = Number(text.replace(',', '.'));
    return text.trim() && value >= lowest && value <= highest ? value : null;
}

function Options({ project, engine, broken, onExport }: Props & { engine: Engine }) {
    const [choice, setChoice] = useState(chosen);
    const change = (changes: Partial<typeof chosen>) => {
        Object.assign(chosen, changes);
        setChoice({ ...chosen });
    };
    const { format } = choice;
    /** The one of the shader comes first, when it has one. */
    const [shape, setShape] = useState<Shape>(project.aspect ?? choice.shape);
    const [duration, setDuration] = useState(() => (format === 'png' ? '' : String(choice.duration[format])));
    const [from, setFrom] = useState(String(choice.from));

    const ownPace = hasOwnPace(project);
    const movie = format === 'png' ? null : format;
    const live = movie !== null && (choice.live || ownPace || broken);
    const asIs = format === 'png' && (choice.side.png === 0 || ownPace || broken);
    const side = choice.side[format];

    const view = engine.size;
    const size = asIs ? view : live ? sizeLike(format, side, view) : sizeOf(format, side, SHAPES[shape] ?? view.width / view.height);
    const seconds = movie ? numberIn(duration, 0.1, LONGEST[movie]) : 0;
    const start = movie && !live ? numberIn(from, 0, 3600) : 0;

    const submit = () => {
        if (seconds === null || start === null) return;
        if (!movie) return onExport(asIs ? { kind: 'snapshot' } : { kind: 'picture', size });
        change({ duration: { ...choice.duration, [movie]: seconds }, ...(!live && { from: start }) });
        const clip = { format: movie, size, rate: choice.rate[movie], duration: seconds };
        onExport(live ? { kind: 'live', clip } : { kind: 'clip', clip, from: start });
    };

    return (
        <form
            className="grid gap-5 pt-1"
            onSubmit={(event) => {
                event.preventDefault();
                submit();
            }}
        >
            <Choice
                title="Format"
                value={format}
                options={(Object.keys(FORMATS) as Format[]).map((value) => ({ value, label: FORMATS[value], disabled: (value === 'mp4' || value === 'webm') && !('VideoEncoder' in window) }))}
                onChange={(format) => {
                    change({ format });
                    if (format !== 'png') setDuration(String(choice.duration[format]));
                }}
                note={'VideoEncoder' in window ? undefined : 'This browser cannot make videos.'}
            />
            {movie && (
                <Choice
                    title="How"
                    text={live ? 'Records what you do with the mouse and the keys, from now on.' : 'Draws each frame at its exact moment, so it is smooth even if your device is slow.'}
                    note={ownPace ? 'A song, a video or a camera goes at its own pace, so this shader can only be recorded live.' : broken ? 'The code has errors, so only what you see can be recorded.' : undefined}
                    value={live}
                    options={[
                        { value: false, label: 'Frame by frame', disabled: ownPace || broken },
                        { value: true, label: 'Live' }
                    ]}
                    onChange={(live) => change({ live })}
                />
            )}
            {!asIs && !live && (
                <Choice
                    title="Shape"
                    value={shape}
                    options={(Object.keys(SHAPES) as Shape[]).map((value) => ({ value, label: SHAPE_NAMES[value] }))}
                    onChange={(shape) => {
                        setShape(shape);
                        change({ shape });
                    }}
                />
            )}
            {(!live || format === 'gif') && (
                <Choice
                    title="Size"
                    value={asIs ? 0 : side}
                    options={[
                        ...(format === 'png' ? [{ value: 0, label: 'As you see it' }] : []),
                        ...SIZES[format].map((value) => ({ value: value as number, label: sideName(format, value), disabled: format === 'png' && (ownPace || broken) }))
                    ]}
                    onChange={(side) => change({ side: { ...choice.side, [format]: side } })}
                />
            )}
            {movie && (
                <>
                    <Choice title="Frames per second" value={choice.rate[movie]} options={RATES[movie].map((value) => ({ value: value as number, label: String(value) }))} onChange={(rate) => change({ rate: { ...choice.rate, [movie]: rate } })} />
                    <div className="flex gap-4">
                        <Seconds label={live ? 'For, at most' : 'Duration'} value={duration} wrong={seconds === null} hint={`Up to ${LONGEST[movie]} s`} onChange={setDuration} />
                        {!live && <Seconds label="From" value={from} wrong={start === null} hint="Of the shader" onChange={setFrom} />}
                    </div>
                </>
            )}
            <div className="flex items-center justify-between gap-4">
                <p className="font-mono text-xs text-muted-foreground tabular-nums">
                    {size.width} × {size.height}
                    {movie && seconds !== null && `, ${Math.max(1, Math.round(seconds * choice.rate[movie]))} frames`}
                </p>
                <Button type="submit" disabled={seconds === null || start === null}>
                    {live ? 'Start recording' : 'Export'}
                </Button>
            </div>
        </form>
    );
}

function Seconds({ label, value, wrong, hint, onChange }: { label: string; value: string; wrong: boolean; hint: string; onChange: (value: string) => void }) {
    const id = `export-${label.replace(/\W+/g, '-').toLowerCase()}`;
    return (
        <div className="grid flex-1 content-start gap-2">
            <Label htmlFor={id}>{label}</Label>
            <div className="relative">
                <Input id={id} inputMode="decimal" autoComplete="off" value={value} aria-invalid={wrong} aria-describedby={`${id}-hint`} onChange={(event) => onChange(event.target.value)} className="pr-8" />
                <span aria-hidden className="absolute inset-y-0 right-3 grid place-items-center text-muted-foreground">
                    s
                </span>
            </div>
            <p id={`${id}-hint`} className={wrong ? 'text-xs text-destructive' : 'text-xs text-muted-foreground'}>
                {hint}
            </p>
        </div>
    );
}
