import { useId, useState, type ComponentProps, type FormEvent, type ReactNode } from 'react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';

interface Props {
    submit: string;
    /** Instead of the text of the button, while it works. */
    working: string;
    /** Gets the text of a field by its name. What it throws is shown with `explain`. */
    onSubmit: (value: (name: string) => string, form: HTMLFormElement) => Promise<void>;
    explain: (error: unknown) => string;
    /** For one inside of something else, instead of a dialog. */
    small?: boolean;
    children: ReactNode;
}

/** Some fields, a button, and what went wrong. */
export function Form({ submit, working, onSubmit, explain, small, children }: Props) {
    const [problem, setProblem] = useState<string | null>(null);
    const [busy, setBusy] = useState(false);

    const send = async (event: FormEvent<HTMLFormElement>) => {
        event.preventDefault();
        if (busy) return;
        const form = event.currentTarget;
        const data = new FormData(form);
        setBusy(true);
        setProblem(null);
        try {
            await onSubmit((name) => String(data.get(name) ?? ''), form);
        } catch (error) {
            setProblem(explain(error));
        }
        setBusy(false);
    };

    return (
        <form onSubmit={(event) => void send(event)} className={small ? 'grid gap-2.5' : 'grid gap-4'}>
            {children}
            {problem && (
                <p role="alert" className="text-destructive">
                    {problem}
                </p>
            )}
            <Button type="submit" size={small ? 'sm' : 'lg'} className={small ? 'justify-self-start' : undefined} aria-disabled={busy}>
                {busy ? working : submit}
            </Button>
        </form>
    );
}

export function Field({ label, hint, children, ...props }: ComponentProps<typeof Input> & { label: string; hint?: string }) {
    const id = useId();
    return (
        <div className="grid gap-2">
            <Label htmlFor={id}>{label}</Label>
            <div className="relative">
                <Input id={id} aria-describedby={hint && `${id}-hint`} className={children ? 'h-9 pr-10' : 'h-9'} {...props} />
                {children}
            </div>
            {hint && (
                <p id={`${id}-hint`} className="text-xs text-muted-foreground">
                    {hint}
                </p>
            )}
        </div>
    );
}
