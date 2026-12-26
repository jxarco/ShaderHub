import type { ReactNode } from 'react';
import { cn } from '@/lib/utils';

/** Buttons of a figure where one is always chosen. */
export function Choice<T extends string | number>({ label, options, value, onChange }: { label: string; options: { value: T; name: ReactNode }[]; value: T; onChange: (value: T) => void }) {
    return (
        <div role="group" aria-label={label} className="flex flex-wrap gap-2">
            {options.map((option) => (
                <button
                    key={option.value}
                    type="button"
                    aria-pressed={option.value === value}
                    onClick={() => onChange(option.value)}
                    className={cn('h-8 rounded-lg border px-2.5 text-sm font-medium outline-none focus-visible:ring-3 focus-visible:ring-ring/50', option.value === value ? 'border-foreground bg-foreground text-background' : 'hover:bg-secondary')}
                >
                    {option.name}
                </button>
            ))}
        </div>
    );
}
