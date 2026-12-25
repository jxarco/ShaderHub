import type { LucideIcon } from 'lucide-react';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';

interface ChoiceProps<T> {
    title: string;
    text?: string;
    note?: string;
    value: T;
    options: readonly { value: T; label: string; Icon?: LucideIcon; disabled?: boolean }[];
    onChange: (value: T) => void;
}

/** Something to choose, with all its options in sight. */
export function Choice<T extends string | number | boolean>({ title, text, note, value, options, onChange }: ChoiceProps<T>) {
    return (
        <div className="grid gap-2.5">
            <div>
                <h3 className="font-medium">{title}</h3>
                {text && <p className="mt-0.5 text-muted-foreground">{text}</p>}
            </div>
            <ToggleGroup
                type="single"
                variant="outline"
                spacing={0}
                aria-label={title}
                value={String(value)}
                onValueChange={(next) => {
                    const option = options.find((option) => String(option.value) === next);
                    if (option) onChange(option.value);
                }}
            >
                {options.map((option) => (
                    <ToggleGroupItem key={String(option.value)} value={String(option.value)} disabled={option.disabled} className="min-w-14 px-3! text-muted-foreground data-[state=on]:bg-accent data-[state=on]:text-foreground">
                        {option.Icon && <option.Icon />}
                        {option.label}
                    </ToggleGroupItem>
                ))}
            </ToggleGroup>
            {note && <p className="text-xs leading-normal text-muted-foreground">{note}</p>}
        </div>
    );
}
