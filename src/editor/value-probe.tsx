import type { Probe } from '@/engine/engine';
import type { ValueType } from '@/engine/inspect';

function format(value: number, kind: ValueType['kind']): string {
    if (kind === 'bool') return value ? 'true' : 'false';
    if (kind !== 'float' || !Number.isFinite(value)) return String(value);
    const size = Math.abs(value);
    return size >= 1e5 || (size > 0 && size < 1e-3) ? value.toExponential(2) : value.toFixed(3);
}

interface Props {
    probe: Probe;
    type: ValueType;
    pinned: boolean;
    /** Canvas size, in its own pixels. */
    width: number;
    height: number;
}

/** The numbers under the pointer, or at the pinned pixel. */
export function ValueProbe({ probe, type, pinned, width, height }: Props) {
    const left = ((probe.x + 0.5) / width) * 100;
    const top = ((probe.y + 0.5) / height) * 100;
    return (
        <>
            {pinned && (
                <div aria-hidden className="pointer-events-none absolute size-3.5 -translate-1/2 rounded-full border-2 border-white outline-1 outline-black" style={{ left: `${left}%`, top: `${top}%` }} />
            )}
            <div
                className="pointer-events-none absolute z-10 rounded-lg border bg-card px-3 py-2 whitespace-nowrap"
                style={{
                    // Towards the side with more room
                    [left > 50 ? 'right' : 'left']: `calc(${left > 50 ? 100 - left : left}% + 16px)`,
                    [top > 50 ? 'bottom' : 'top']: `calc(${top > 50 ? 100 - top : top}% + 16px)`
                }}
            >
                <p className="flex gap-3 font-mono text-sm font-medium tabular-nums">
                    {probe.values ? probe.values.slice(0, type.components).map((value, i) => <span key={i}>{format(value, type.kind)}</span>) : <span className="font-sans">Not run here</span>}
                </p>
                <p className="mt-0.5 text-xs text-muted-foreground">
                    pixel {probe.x}, {height - 1 - probe.y}
                </p>
            </div>
        </>
    );
}
