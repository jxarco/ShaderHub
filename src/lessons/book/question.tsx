import { Check, X } from 'lucide-react';
import { useState, type ReactNode } from 'react';
import type { Project } from '@/format/project';
import { cn } from '@/lib/utils';
import { Picture } from './picture';

export interface Option {
    label: string;
    picture?: Project;
    right?: true;
    /** Why it is right, or what it would take for it to be. */
    why: ReactNode;
}

/** Thinking about it first is what makes the explanation stay. There is only one try, and every option gets its reason. */
export function Question({ children, options, onAnswer }: { children: ReactNode; options: Option[]; onAnswer?: () => void }) {
    const [chosen, setChosen] = useState<number | null>(null);
    const answered = chosen !== null;
    const pictures = options.some(({ picture }) => picture);
    return (
        <div className={cn('flex flex-col gap-4', pictures ? 'max-w-[760px]' : 'max-w-[680px]')}>
            <div className="text-[17px] leading-[1.7]">{children}</div>
            <ul className={pictures ? 'grid grid-cols-1 gap-3 min-[480px]:grid-cols-3' : 'grid gap-2.5'}>
                {options.map(({ label, picture, right, why }, i) => (
                    <li key={label}>
                        <button
                            type="button"
                            aria-pressed={chosen === i}
                            disabled={answered}
                            onClick={() => {
                                setChosen(i);
                                onAnswer?.();
                            }}
                            className={cn(
                                'flex h-full w-full flex-col overflow-hidden rounded-xl border bg-card text-left transition-colors outline-none focus-visible:ring-3 focus-visible:ring-ring/50 disabled:cursor-default',
                                !answered && 'hover:border-foreground/40 hover:bg-secondary',
                                answered && right && 'border-success',
                                answered && chosen === i && !right && 'border-destructive'
                            )}
                        >
                            {picture && <Picture project={picture} label={label} className="aspect-square w-full bg-black" />}
                            <span className="flex items-start gap-2 px-4 py-3">
                                <span className="min-w-0 flex-1">
                                    <span className="block font-medium">{label}</span>
                                    {answered && <span className="mt-1 block text-sm leading-relaxed text-muted-foreground">{why}</span>}
                                </span>
                                {answered && right && <Check aria-label="Right" className="mt-0.5 size-5 shrink-0 text-success" />}
                                {answered && chosen === i && !right && <X aria-label="Not this one" className="mt-0.5 size-5 shrink-0 text-destructive" />}
                            </span>
                        </button>
                    </li>
                ))}
            </ul>
        </div>
    );
}
