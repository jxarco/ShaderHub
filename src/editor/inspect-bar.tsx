import { Eye, X } from 'lucide-react';
import { IconButton } from '@/components/icon-button';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';
import type { InspectionOutcome } from '@/engine/engine';
import { INSPECT_MODES, type InspectMode } from '@/engine/inspect';

const MODES: Record<InspectMode, { label: string; hint: string }> = {
    direct: { label: 'Direct', hint: 'The value as a color' },
    signed: { label: 'Signed', hint: 'From -1 to 1, with 0 in the middle' },
    fract: { label: 'Fract', hint: 'Only the fractional part, to see how fast it changes' },
    length: { label: 'Length', hint: 'The size of the vector' }
};

const PROBLEMS = {
    broken: 'Fix the errors in the code to update this',
    unsupported: 'This has no value to show here'
};

interface Props {
    outcome: InspectionOutcome | null;
    mode: InspectMode;
    onMode: (mode: InspectMode) => void;
    onStop: () => void;
}

export function InspectBar({ outcome, mode, onMode, onStop }: Props) {
    return (
        <div className="absolute inset-x-3 top-3 z-10 flex cursor-default flex-wrap items-center gap-x-3 gap-y-1 rounded-lg border bg-card py-1 pr-1 pl-3 text-sm">
            <span className="flex items-center gap-2 font-medium text-inspect">
                <Eye className="size-4" /> Inspecting
            </span>
            <p role="status" className="flex min-w-0 flex-1 flex-wrap items-baseline gap-x-2.5">
                {outcome ? (
                    <>
                        <span className="max-w-full truncate font-mono font-medium">{outcome.expression}</span>
                        <span className={outcome.status === 'shown' ? 'font-mono text-xs text-muted-foreground' : 'text-xs text-muted-foreground'}>
                            {outcome.status === 'shown' ? outcome.type.name : PROBLEMS[outcome.status]}
                        </span>
                    </>
                ) : (
                    <span className="text-muted-foreground">Click a name or select an expression</span>
                )}
            </p>
            <div className="ml-auto flex items-center gap-1">
                <ToggleGroup type="single" size="sm" spacing={0} aria-label="How to show the value" value={mode} onValueChange={(value) => value && onMode(value as InspectMode)}>
                    {INSPECT_MODES.map((value) => (
                        <ToggleGroupItem key={value} value={value} title={MODES[value].hint}>
                            {MODES[value].label}
                        </ToggleGroupItem>
                    ))}
                </ToggleGroup>
                <IconButton label="Stop inspecting" onClick={onStop}>
                    <X />
                </IconButton>
            </div>
        </div>
    );
}
