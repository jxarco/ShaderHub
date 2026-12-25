import { Eye, EyeOff } from 'lucide-react';
import { useId, useState, type ComponentProps, type FormEvent, type ReactNode } from 'react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { PASSWORD_LENGTH } from '@/data/account';

interface Props {
    submit: string;
    /** Instead of the text of the button, while it works. */
    working: string;
    /** Gets the text of a field by its name. What it throws is shown with `explain`. */
    onSubmit: (value: (name: string) => string, form: HTMLFormElement) => Promise<void>;
    explain: (error: unknown) => string;
    children: ReactNode;
}

/** A form about an account: some fields, a button, and what went wrong. */
export function AccountForm({ submit, working, onSubmit, explain, children }: Props) {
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
        <form onSubmit={(event) => void send(event)} className="grid gap-4">
            {children}
            {problem && (
                <p role="alert" className="text-destructive">
                    {problem}
                </p>
            )}
            <Button type="submit" size="lg" aria-disabled={busy}>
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

/** It can be shown, which is better than writing it twice. */
export function PasswordField({ isNew = false, ...props }: { label: string; name: string; isNew?: boolean }) {
    const [shown, setShown] = useState(false);
    return (
        <Field
            type={shown ? 'text' : 'password'}
            autoComplete={isNew ? 'new-password' : 'current-password'}
            autoCapitalize="none"
            spellCheck={false}
            required
            minLength={isNew ? PASSWORD_LENGTH : undefined}
            hint={isNew ? `At least ${PASSWORD_LENGTH} characters` : undefined}
            {...props}
        >
            <Button type="button" variant="ghost" size="icon-sm" className="absolute top-1 right-1 text-muted-foreground" aria-label="Show the password" aria-pressed={shown} onClick={() => setShown(!shown)}>
                {shown ? <EyeOff /> : <Eye />}
            </Button>
        </Field>
    );
}

export const EmailField = (props: { defaultValue?: string; autoFocus?: boolean }) => <Field label="Email" name="email" type="email" autoComplete="username" required {...props} />;

export const HandleField = () => <Field label="Username" name="handle" autoFocus autoComplete="off" autoCapitalize="none" spellCheck={false} required hint="Everyone sees it, and it is in the address of your page" />;
