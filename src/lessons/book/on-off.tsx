import { Check } from 'lucide-react';
import type { ReactNode } from 'react';
import { Toggle } from '@/components/ui/toggle';

/** A part of a figure that can be taken away. The box says if it is there, even without the others next to it to compare. */
export function OnOff({ on, onChange, children }: { on: boolean; onChange: (on: boolean) => void; children: ReactNode }) {
    return (
        <Toggle variant="outline" pressed={on} onPressedChange={onChange} className="gap-2 bg-transparent! hover:bg-muted! data-[state=off]:text-muted-foreground">
            <span className="grid size-4 place-items-center rounded-[4px] border border-current group-data-[state=on]/toggle:border-foreground group-data-[state=on]/toggle:bg-foreground group-data-[state=on]/toggle:text-background">
                {on && <Check className="size-3" strokeWidth={3.5} />}
            </span>
            {children}
        </Toggle>
    );
}
