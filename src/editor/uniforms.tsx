import { Plus, SlidersHorizontal, X } from 'lucide-react';
import { useState } from 'react';
import { toast } from 'sonner';
import { IconButton } from '@/components/icon-button';
import { Button } from '@/components/ui/button';
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu';
import { Input } from '@/components/ui/input';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { Slider } from '@/components/ui/slider';
import { isUniformName, MAX_UNIFORMS, UNIFORM_SIZES, type Pass, type Uniform, type UniformType } from '@/format/project';

const TYPES: Record<UniformType, string> = { float: 'Number', color: 'Color', vec2: '2 numbers', vec3: '3 numbers', vec4: '4 numbers' };
const COMPONENTS = ['x', 'y', 'z', 'w'];

const toHex = (color: number[]) => `#${color.map((value) => Math.round(Math.min(1, Math.max(0, value)) * 255).toString(16).padStart(2, '0')).join('')}`;
const fromHex = (hex: string) => [1, 3, 5].map((at) => Number((parseInt(hex.slice(at, at + 2), 16) / 255).toFixed(4)));

function createUniform(type: UniformType, taken: string[]): Uniform {
    const base = type === 'color' ? 'iColor' : 'iValue';
    let name = base;
    for (let i = 2; taken.includes(name); i++) name = `${base}${i}`;
    return { name, type, value: Array<number>(UNIFORM_SIZES[type]).fill(type === 'color' ? 1 : 0.5), min: 0, max: 1 };
}

interface Props {
    pass: Pass;
    /** Receives a function, so moving two controls at once does not lose either. */
    onChange: (change: (uniforms: Uniform[]) => Uniform[]) => void;
}

/** Values of the pass that you can change without touching the code. */
export function Uniforms({ pass, onChange }: Props) {
    const { uniforms = [] } = pass;
    const names = uniforms.map(({ name }) => name);
    const replace = (name: string, next: Uniform) => onChange((current) => current.map((uniform) => (uniform.name === name ? next : uniform)));

    const remove = (uniform: Uniform) => {
        const index = uniforms.indexOf(uniform);
        onChange((current) => current.filter(({ name }) => name !== uniform.name));
        toast(`${uniform.name} removed`, {
            action: { label: 'Undo', onClick: () => onChange((current) => (current.some(({ name }) => name === uniform.name) ? current : current.toSpliced(index, 0, uniform))) }
        });
    };

    return (
        <section aria-label="Uniforms" className="flex flex-col gap-2 border-t p-4">
            <div className="flex items-center justify-between gap-3">
                <h2 className="text-sm font-medium">
                    Uniforms <span className="font-normal text-muted-foreground">of {pass.name}</span>
                </h2>
                {uniforms.length < MAX_UNIFORMS && (
                    <DropdownMenu>
                        <DropdownMenuTrigger asChild>
                            <Button variant="outline" size="sm">
                                <Plus /> Add
                            </Button>
                        </DropdownMenuTrigger>
                        <DropdownMenuContent align="end">
                            {(Object.keys(TYPES) as UniformType[]).map((type) => (
                                <DropdownMenuItem key={type} onSelect={() => onChange((current) => [...current, createUniform(type, names)])}>
                                    {TYPES[type]}
                                </DropdownMenuItem>
                            ))}
                        </DropdownMenuContent>
                    </DropdownMenu>
                )}
            </div>
            {uniforms.length ? (
                <ul className="flex flex-col gap-1.5">
                    {uniforms.map((uniform) => (
                        <li key={uniform.name} className="flex items-start gap-2">
                            <NameField uniform={uniform} taken={names} onRename={(name) => replace(uniform.name, { ...uniform, name })} />
                            <div className="flex min-w-0 flex-1 flex-col">
                                <ValueControl uniform={uniform} onChange={(value) => replace(uniform.name, { ...uniform, value })} />
                            </div>
                            <div className="flex shrink-0">
                                {uniform.type !== 'color' && <Limits uniform={uniform} onChange={(next) => replace(uniform.name, next)} />}
                                <IconButton label={`Remove ${uniform.name}`} onClick={() => remove(uniform)}>
                                    <X />
                                </IconButton>
                            </div>
                        </li>
                    ))}
                </ul>
            ) : (
                <p className="text-sm text-muted-foreground">Add a value to change it with a control, and use its name in the code.</p>
            )}
        </section>
    );
}

/** The name only changes when you finish writing it: half a name would break the code. */
function NameField({ uniform, taken, onRename }: { uniform: Uniform; taken: string[]; onRename: (name: string) => void }) {
    const [draft, setDraft] = useState<string | null>(null);
    const name = draft?.trim() ?? uniform.name;
    const valid = isUniformName(name) && (name === uniform.name || !taken.includes(name));
    const finish = () => {
        if (draft !== null && valid && name !== uniform.name) onRename(name);
        setDraft(null);
    };
    return (
        <input
            aria-label={`Name of ${uniform.name}`}
            aria-invalid={!valid}
            title={valid ? undefined : 'Use letters and numbers, and a name that is not taken'}
            spellCheck={false}
            autoCapitalize="off"
            value={draft ?? uniform.name}
            onChange={(event) => setDraft(event.target.value)}
            onBlur={finish}
            onKeyDown={(event) => {
                if (event.key === 'Enter') event.currentTarget.blur();
                if (event.key === 'Escape') {
                    event.preventDefault();
                    setDraft(null);
                }
            }}
            className="h-8 w-28 shrink-0 rounded-md px-1.5 font-mono text-xs outline-none hover:bg-secondary focus-visible:bg-secondary focus-visible:ring-2 focus-visible:ring-ring/50 aria-invalid:ring-2 aria-invalid:ring-destructive sm:w-32"
        />
    );
}

function ValueControl({ uniform: { name, type, value, min, max, step }, onChange }: { uniform: Uniform; onChange: (value: number[]) => void }) {
    if (type === 'color') {
        return (
            <label className="flex h-8 items-center gap-2.5 font-mono text-xs text-muted-foreground">
                <input type="color" aria-label={name} value={toHex(value)} onChange={(event) => onChange(fromHex(event.target.value))} className="h-6 w-10 cursor-pointer rounded-md border bg-transparent p-0.5" />
                {toHex(value)}
            </label>
        );
    }
    return value.map((number, i) => {
        const label = value.length > 1 ? `${name}.${COMPONENTS[i]}` : name;
        const set = (next: number) => onChange(value.map((old, j) => (j === i ? next : old)));
        return (
            <div key={i} className="flex h-8 items-center gap-3">
                <Slider aria-label={label} min={min} max={Math.max(max, min)} step={step ?? ((max - min) / 1000 || 0.001)} value={[number]} onValueChange={([next]) => set(next)} />
                <NumberField label={`${label}, as a number`} value={number} onChange={set} className="w-18" />
            </div>
        );
    });
}

/** Keeps what you are writing, even when it is not a number yet. */
function NumberField({ label, value, onChange, className }: { label: string; value: number; onChange: (value: number) => void; className?: string }) {
    const [draft, setDraft] = useState<string | null>(null);
    return (
        <Input
            type="text"
            inputMode="decimal"
            aria-label={label}
            value={draft ?? String(Number(value.toFixed(4)))}
            onChange={(event) => {
                setDraft(event.target.value);
                const next = Number(event.target.value.replace(',', '.'));
                if (event.target.value.trim() && Number.isFinite(next)) onChange(next);
            }}
            onBlur={() => setDraft(null)}
            className={`h-7 shrink-0 px-2 font-mono text-xs! tabular-nums ${className ?? ''}`}
        />
    );
}

function Limits({ uniform, onChange }: { uniform: Uniform; onChange: (uniform: Uniform) => void }) {
    return (
        <Popover>
            <PopoverTrigger asChild>
                <Button variant="ghost" size="icon" aria-label={`Limits of ${uniform.name}`}>
                    <SlidersHorizontal />
                </Button>
            </PopoverTrigger>
            <PopoverContent align="end" className="w-56 gap-2 p-3">
                {(['min', 'max', 'step'] as const).map((key) => (
                    <div key={key} className="flex items-center justify-between gap-3">
                        <span className="text-muted-foreground">{{ min: 'Lowest', max: 'Highest', step: 'Step' }[key]}</span>
                        <NumberField
                            label={`${{ min: 'Lowest', max: 'Highest', step: 'Step' }[key]} value of ${uniform.name}`}
                            value={uniform[key] ?? 0}
                            onChange={(value) => onChange({ ...uniform, [key]: key === 'step' && value <= 0 ? undefined : value })}
                            className="w-24"
                        />
                    </div>
                ))}
            </PopoverContent>
        </Popover>
    );
}
