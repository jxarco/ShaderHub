import type { ReactNode } from 'react';
import { Slider } from '@/components/ui/slider';

/** A number of a figure that can be moved: its name, a slider and its value. */
export function Control({ name, label, value, text, min, max, step, onChange }: { name: ReactNode; label: string; value: number; text: string; min: number; max: number; step: number; onChange: (value: number) => void }) {
    return (
        <div className="flex min-w-56 flex-1 items-center gap-4 text-sm">
            <span className="min-w-20 shrink-0">{name}</span>
            <Slider aria-label={label} min={min} max={max} step={step} value={[value]} onValueChange={([to]) => onChange(to)} />
            <span className="w-14 shrink-0 text-right font-mono tabular-nums">{text}</span>
        </div>
    );
}

/** The row of a figure with what can be changed. */
export const Controls = ({ children }: { children: ReactNode }) => <div className="flex flex-wrap items-center gap-x-6 gap-y-3 border-t px-5 py-3.5">{children}</div>;
