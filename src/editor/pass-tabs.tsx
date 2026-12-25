import { Box, Cpu, Cuboid, FileCode, Layers, Plus, X } from 'lucide-react';
import { useEffect, useRef } from 'react';
import { IconButton } from '@/components/icon-button';
import { Button } from '@/components/ui/button';
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu';
import type { Engine } from '@/engine/engine';
import type { Diagnostic } from '@/engine/types';
import { canAddPass, isDrawable, type Pass, type PassType, type Project } from '@/format/project';
import { cn } from '@/lib/utils';

const THUMBNAIL_INTERVAL = 1000;

const ADDABLE: { type: PassType; label: string; hint: string; Icon: typeof Box }[] = [
    { type: 'common', label: 'Common', hint: 'Code shared by every pass', Icon: FileCode },
    { type: 'buffer', label: 'Buffer', hint: 'Draws to a texture other passes can read', Icon: Layers },
    { type: 'volume', label: 'Volume', hint: 'Fills a 3D texture other passes can read', Icon: Cuboid },
    { type: 'compute', label: 'Compute', hint: 'Writes wherever it wants, and has memory', Icon: Cpu },
    { type: 'mesh', label: 'Mesh', hint: 'Draws a 3D model', Icon: Box },
    { type: 'image', label: 'Image', hint: 'Draws the final result', Icon: Layers }
];

function PassThumbnail({ engine, passId }: { engine: Engine | null; passId: string }) {
    const canvas = useRef<HTMLCanvasElement>(null);
    useEffect(() => {
        if (!engine) return;
        const draw = () => document.hidden || engine.capture(canvas.current!, passId);
        const first = setTimeout(draw, 150);
        const timer = setInterval(draw, THUMBNAIL_INTERVAL);
        return () => {
            clearTimeout(first);
            clearInterval(timer);
        };
    }, [engine, passId]);
    return <canvas ref={canvas} width={96} height={60} aria-hidden className="h-7.5 w-12 rounded-sm bg-black" />;
}

interface Props {
    project: Project;
    selectedId: string;
    diagnostics: Diagnostic[];
    engine: Engine | null;
    onSelect: (id: string) => void;
    onAdd: (type: PassType) => void;
    onRemove: (pass: Pass) => void;
}

export function PassTabs({ project, selectedId, diagnostics, engine, onSelect, onAdd, onRemove }: Props) {
    const addable = ADDABLE.filter(({ type }) => canAddPass(project, type));
    const drawable = project.passes.filter(isDrawable).length;
    return (
        <div className="flex flex-wrap items-center gap-1.5 border-b px-2.5 py-2">
            {project.passes.map((pass) => {
                const selected = pass.id === selectedId;
                const failed = diagnostics.some(({ passId }) => passId === pass.id);
                const removable = !isDrawable(pass) || drawable > 1;
                return (
                    <div key={pass.id} className={cn('flex items-center rounded-lg border', selected ? 'border-input bg-secondary' : 'text-muted-foreground')}>
                        <button
                            type="button"
                            aria-pressed={selected}
                            onClick={() => onSelect(pass.id)}
                            className="flex h-10 items-center gap-2.5 rounded-lg pr-3 pl-1.5 text-sm font-medium outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50"
                        >
                            {isDrawable(pass) ? <PassThumbnail engine={engine} passId={pass.id} /> : <FileCode className="mx-1.5 size-4" />}
                            {pass.name}
                            {failed && <span role="img" aria-label="Has errors" className="size-2 rounded-full bg-destructive" />}
                        </button>
                        {selected && removable && (
                            <Button variant="ghost" size="icon-sm" className="mr-1.5 -ml-1.5" aria-label={`Remove ${pass.name}`} onClick={() => onRemove(pass)}>
                                <X />
                            </Button>
                        )}
                    </div>
                );
            })}
            <DropdownMenu>
                <DropdownMenuTrigger asChild>
                    <IconButton label="Add pass">
                        <Plus />
                    </IconButton>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="start" className="w-72">
                    {addable.map(({ type, label, hint, Icon }) => (
                        <DropdownMenuItem key={type} onSelect={() => onAdd(type)} className="items-start gap-2.5">
                            <Icon className="mt-0.5" />
                            <span>
                                <span className="block font-medium">{label}</span>
                                <span className="text-muted-foreground">{hint}</span>
                            </span>
                        </DropdownMenuItem>
                    ))}
                </DropdownMenuContent>
            </DropdownMenu>
        </div>
    );
}
