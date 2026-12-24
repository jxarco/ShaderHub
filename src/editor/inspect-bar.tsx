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
    const modes = (
        <ToggleGroup type="single" size="sm" spacing={0} aria-label="How to show the value" value={mode} onValueChange={(value) => value && onMode(value as InspectMode)}>
            {INSPECT_MODES.map((value) => (
                <ToggleGroupItem key={value} value={value} title={MODES[value].hint}>
                    {MODES[value].label}
                </ToggleGroupItem>
            ))}
        </ToggleGroup>
    );
    return (
        <>
            <div className="absolute inset-x-3 top-3 z-10 flex cursor-default items-center gap-x-3 rounded-lg border bg-card py-1 pr-1 pl-3 text-sm @max-2xs:inset-x-1.5 @max-2xs:top-1.5 @max-2xs:gap-x-2 @max-2xs:pl-2">
                <span className="flex items-center gap-2 font-medium text-inspect">
                    <Eye className="size-4" /> <span className="@max-lg:sr-only">Inspecting</span>
                </span>
                <p role="status" className="flex min-w-0 flex-1 items-baseline gap-x-2.5">
                    {outcome ? (
                        <>
                            <span className="truncate font-mono font-medium">{outcome.expression}</span>
                            <span className={outcome.status === 'shown' ? 'font-mono text-xs text-muted-foreground @max-2xs:hidden' : 'text-xs text-muted-foreground'}>
                                {outcome.status === 'shown' ? outcome.type.name : PROBLEMS[outcome.status]}
                            </span>
                        </>
                    ) : (
                        <span className="text-muted-foreground">Click a name or select an expression</span>
                    )}
                </p>
                <div className="@max-md:hidden">{modes}</div>
                <IconButton label="Stop inspecting" onClick={onStop}>
                    <X />
                </IconButton>
            </div>
            {/* A narrow canvas has no room for them in the bar, and a tiny one has no room at all */}
            <div className="absolute bottom-3 left-1/2 z-10 hidden -translate-x-1/2 cursor-default rounded-lg border bg-card p-1 @max-md:block @max-2xs:hidden">{modes}</div>
        </>
    );
}
